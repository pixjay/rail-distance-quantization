"""Validated host interface for the non-actuating, isolated C3 subscriber."""

import json
import math
import queue
import re
import threading
import time
import uuid
from pathlib import Path

import paho.mqtt.client as mqtt

INPUT = "brickscout/quantization/infer-replay-01"
OUTPUT = "brickscout/quantization/c3-infer-01"
MODELS = ("Float32", "PTQ-W8A8", "QAT-W8A8", "PTQ-W4A4", "QAT-W4A4")
TOKEN = re.compile(r"[0-9a-f]{32}\Z")


def parse_state(text):
    f = text.split(",")
    if (
        len(f) < 5
        or f[0] != "STATE"
        or f[1] not in ("v1", "v2")
        or not TOKEN.fullmatch(f[2])
    ):
        raise ValueError("Malformed inference state")
    if not f[3].isascii() or not f[3].isdecimal():
        raise ValueError("Invalid state sequence")
    seq = int(f[3])
    token = f[4]
    if not 0 <= seq <= 0xFFFFFFFF or token != (
        "NA" if seq == 0 else f[2][:24] + format(seq, "08x")
    ):
        raise ValueError("Invalid state identity")
    values = {}
    version = f[1]
    for item in f[5:]:
        k, v = item.split("=", 1)
        if k in values:
            raise ValueError("Duplicate state field")
        if k == "input_prefix":
            if v not in {INPUT, "brickscout/quantization/pilot-01"}:
                raise ValueError("Invalid input namespace")
            values[k] = v
        elif k == "last_drop":
            if v not in {
                "none",
                "status_publish",
                "rx_length",
                "rx_incomplete",
                "prediction_publish",
                "session_timeout",
                "transport",
                "subscribe",
                "motor_status_publish",
            }:
                raise ValueError("Invalid drop reason")
            values[k] = v
        else:
            if not v.isascii() or not v.isdecimal():
                raise ValueError("Invalid state number")
            values[k] = int(v)
    names = {"phase", "fault", "armed", "samples", "windows", "heap"}
    if version == "v2":
        names |= {"last_drop", "rx_bytes", "rx_ms", "rx_faults", "input_prefix"}
    if (
        set(values) != names
        or values["phase"] > 5
        or values["fault"] > 16
        or values["armed"] not in (0, 1)
    ):
        raise ValueError("Invalid lifecycle state")
    return dict(version=version, boot=f[2], sequence=seq, token=token, **values)


def parse_prediction(text):
    f = text.split(",")
    if (
        len(f) != 12
        or f[:2] != ["PRED", "v1"]
        or not TOKEN.fullmatch(f[2])
        or f[6] != "provisional=1"
    ):
        raise ValueError("Malformed prediction")
    sequence, start, end = map(int, f[3:6])
    if (
        not 1 <= sequence <= 0xFFFFFFFF
        or start < 0
        or start % 500000
        or end - start != 500000
    ):
        raise ValueError("Invalid prediction window")
    values = {}
    for item in f[7:]:
        k, v = item.split("=", 1)
        if k in values:
            raise ValueError("Duplicate model")
        values[k] = float(v)
    if set(values) != set(MODELS) or not all(math.isfinite(x) for x in values.values()):
        raise ValueError("Invalid model set/value")
    return dict(
        token=f[2], sequence=sequence, start_us=start, end_us=end, speeds=values
    )


class Broker:
    def __init__(self, project, out):
        self.configuration = json.loads(
            (project / "local/mqtt/connection.json").read_text()
        )
        self.account = json.loads((project / "local/mqtt/inference.json").read_text())
        self.out = out
        out.mkdir(exist_ok=False)
        self.events = []
        self.queue = queue.Queue()
        self.clients = []
        self.log = (out / "events.jsonl").open("w")
        self.boot = None
        self.sequence = 0

    def make(self, role, client_id=None):
        c = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2,
            client_id=client_id or "infer-" + uuid.uuid4().hex,
            reconnect_on_failure=False,
        )
        c.username_pw_set(role["username"], role["password"])
        ready = threading.Event()
        accepted = []
        c.on_connect = lambda client, u, f, r, p: (
            accepted.append(not r.is_failure),
            ready.set(),
        )
        c.connect(
            self.configuration["broker_host_from_this_computer"],
            self.configuration["port"],
            keepalive=20,
        )
        c.loop_start()
        self.clients.append(c)
        if not ready.wait(5) or not accepted[0]:
            raise ConnectionError("Broker connection rejected")
        return c

    def connect(self):
        self.observer = self.make(self.configuration["recorder"])
        subscribed = threading.Event()
        self.observer.on_message = lambda c, u, m: self.queue.put(
            dict(
                at=time.monotonic(),
                topic=m.topic,
                retained=m.retain,
                payload=m.payload.decode("ascii", errors="replace"),
            )
        )
        self.observer.on_subscribe = lambda *args: subscribed.set()
        self.observer.subscribe(OUTPUT + "/#", 1)
        if not subscribed.wait(5):
            raise TimeoutError("Observer subscription not acknowledged")
        self.publisher = self.make(self.configuration["device"])
        e = self.wait(lambda e: e["topic"] == OUTPUT + "/status", 20)
        s = parse_state(e["payload"])
        if e["retained"]:
            raise ValueError("Retained state cannot establish a connection")
        self.boot = s["boot"]
        self.sequence = s["sequence"]
        if s["armed"] and s["phase"] != 4:
            self.publish(self.observer, OUTPUT + "/command", "INVALID")
            self.wait_state(lambda s: not s["armed"])
        return s

    def pump(self, seconds=0.1):
        try:
            e = self.queue.get(timeout=seconds)
        except queue.Empty:
            return None
        self.events.append(e)
        self.log.write(json.dumps(e) + "\n")
        self.log.flush()
        return e

    def drain(self):
        while self.pump(0) is not None:
            pass

    def wait(self, predicate, seconds=10):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            e = self.pump()
            if e is not None and predicate(e):
                return e
        raise TimeoutError("Expected inference event absent")

    def wait_state(self, predicate, seconds=10):
        def matches(e):
            if e["topic"] != OUTPUT + "/status":
                return False
            if e["retained"]:
                raise ValueError("Retained lifecycle state")
            return predicate(parse_state(e["payload"]))

        return parse_state(self.wait(matches, seconds)["payload"])

    @staticmethod
    def publish(client, topic, payload, retain=False, qos=1):
        info = client.publish(topic, payload, qos=qos, retain=retain)
        info.wait_for_publish(timeout=3)
        if not info.is_published():
            raise TimeoutError("Publication acknowledgement absent")

    def arm(self, duration):
        self.drain()
        self.sequence += 1
        if self.sequence > 0xFFFFFFFF:
            raise ValueError("Sequence exhausted")
        token = self.boot[:24] + format(self.sequence, "08x")
        self.publish(
            self.observer,
            OUTPUT + "/command",
            f"ARM,{self.boot},{self.sequence},{duration}",
        )
        s = self.wait_state(
            lambda s: s["boot"] == self.boot and s["token"] == token and s["armed"] == 1
        )
        if s["phase"] != 0 or s["samples"] or s["windows"]:
            raise ValueError("Arm did not establish clean history")
        return token

    def close(self):
        for c in self.clients:
            c.disconnect()
            c.loop_stop()
        self.drain()
        self.log.close()
