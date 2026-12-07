"""Control the unloaded C3 MQTT diagnostic; movement requires --unloaded-ready."""

import argparse
import json
import socket
import threading
import time
import uuid
from collections import deque
from pathlib import Path

import paho.mqtt.client as mqtt

PROJECT = Path(__file__).resolve().parents[1]
PREFIX = "brickscout/quantization/c3-ir-01"
FIRMWARE = "c3_ir_mqtt_v0.4"
TRAIN_FIRMWARE = "c3_train_inference_v0.1.1"


class Link:
    def __init__(self, firmware=FIRMWARE):
        if firmware not in (FIRMWARE, TRAIN_FIRMWARE):
            raise ValueError("Unsupported motor firmware profile")
        self.firmware = firmware
        settings = json.loads((PROJECT / "local/mqtt/connection.json").read_text())
        if settings["tls"]:
            raise RuntimeError(
                "This bench tool uses the existing local plaintext endpoint"
            )
        self.settings = settings
        self.condition = threading.Condition()
        self.samples = deque(maxlen=64)
        self.events = []
        self.connected = threading.Event()
        self.error = None
        self.client = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2,
            client_id=f"brickscout-c3-host-{uuid.uuid4().hex[:12]}",
        )
        self.client.connect_timeout = 5
        self.client.username_pw_set(
            settings["recorder"]["username"], settings["recorder"]["password"]
        )
        self.client.on_connect = self.on_connect
        self.client.on_message = self.on_message
        self.client.on_socket_open = self.on_socket_open

    def on_socket_open(self, client, userdata, sock):
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def on_connect(self, client, userdata, flags, reason, properties):
        if reason.is_failure:
            self.error = f"Broker rejected connection: {reason}"
        else:
            client.subscribe(PREFIX + "/status", qos=0)
        self.connected.set()

    def on_message(self, client, userdata, message):
        if message.retain:
            return
        try:
            value = json.loads(message.payload)
        except (ValueError, UnicodeDecodeError):
            return
        if not isinstance(value, dict) or value.get("firmware") != self.firmware:
            return
        now = time.monotonic()
        with self.condition:
            self.samples.append((now, value))
            self.events.append(
                {"host_monotonic": now, "direction": "RX", "state": value}
            )
            self.condition.notify_all()

    def open(self):
        self.client.connect(
            self.settings["broker_host_from_this_computer"],
            self.settings["port"],
            keepalive=5,
        )
        self.client.loop_start()
        if not self.connected.wait(6):
            raise RuntimeError("Broker connection timeout")
        if self.error:
            raise RuntimeError(self.error)

    def close(self):
        self.client.disconnect()
        self.client.loop_stop()

    def wait(self, predicate, timeout=5, after=0):
        until = time.monotonic() + timeout
        with self.condition:
            while True:
                now = time.monotonic()
                for received, value in reversed(self.samples):
                    if received >= after and now - received < 0.75 and predicate(value):
                        return value
                if now >= until:
                    raise RuntimeError("No fresh matching C3 status before timeout")
                self.condition.wait(min(0.1, until - now))

    def send(self, text):
        started = time.monotonic()
        info = self.client.publish(PREFIX + "/command", text, qos=0, retain=False)
        if info.rc != mqtt.MQTT_ERR_SUCCESS:
            raise RuntimeError("Command publication failed")
        info.wait_for_publish(timeout=2)
        if not info.is_published():
            raise RuntimeError("Command publication timed out")
        self.events.append(
            {"host_monotonic": time.monotonic(), "direction": "TX", "command": text}
        )
        return started


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["status", "stop", "jog"])
    parser.add_argument("--direction", choices=["FWD", "REV"], default="FWD")
    parser.add_argument("--step", type=int, choices=range(1, 8), default=1)
    parser.add_argument("--duration-ms", type=int, choices=[200, 2000], default=200)
    parser.add_argument("--unloaded-ready", action="store_true")
    parser.add_argument(
        "--log",
        type=Path,
        help="Save status/command evidence; contains no broker credentials",
    )
    parser.add_argument(
        "--combined",
        action="store_true",
        help="Select explicitly qualified combined inference/IR firmware",
    )
    args = parser.parse_args()
    if args.action == "jog" and not args.unloaded_ready:
        parser.error("jog requires --unloaded-ready after securing all wheels clear")
    link = Link(TRAIN_FIRMWARE if args.combined else FIRMWARE)
    armed = False
    try:
        link.open()
        if args.action == "status":
            state = link.wait(
                lambda s: s.get("link") is True and len(s.get("session", "")) == 32
            )
        elif args.action == "stop":
            started = link.send("STOP")
            state = link.wait(
                lambda s: s.get("command") == "STOP"
                and s.get("mode") == "IDLE"
                and s.get("stops") == 5,
                after=started,
            )
        else:
            state = link.wait(
                lambda s: s.get("link") is True
                and s.get("mode") == "IDLE"
                and len(s.get("session", "")) == 32
            )
            session = state["session"]
            seq = state["seq"] + 1
            if not 1 <= seq < 0xFFFFFFFF - 64:
                raise RuntimeError("Sequence exhausted; reconnect/reset before jogging")
            before = state["jogs"]
            armed = True
            link.send(f"ARM {session} {seq} {(state['t_ms'] + 1500) & 0xFFFFFFFF}")
            state = link.wait(
                lambda s: s.get("session") == session
                and s.get("seq") == seq
                and s.get("mode") == "ARMED"
            )
            seq += 1
            jog_seq = seq
            link.send(
                f"JOG {session} {seq} {(state['t_ms'] + 1500) & 0xFFFFFFFF} {args.direction} {args.step} {args.duration_ms}"
            )
            until = time.monotonic() + 6
            next_keep = time.monotonic() + 0.08
            while True:
                state = link.wait(lambda s: s.get("session") == session, timeout=0.25)
                if state.get("mode") == "FAULT":
                    raise RuntimeError("C3 IR fault; use manual stop")
                if state.get("jogs") == before + 1 and state.get("seq", 0) >= jog_seq:
                    if state.get("mode") == "IDLE" and state.get("stops") == 5:
                        break
                    if (
                        state.get("mode") == "STOPPING"
                        and state.get("stop_cause") != "duration"
                    ):
                        raise RuntimeError(
                            f"Pulse stopped early: {state.get('stop_cause')}"
                        )
                    if (
                        args.duration_ms > 200
                        and state.get("mode") in ("QUEUED", "DRIVING")
                        and time.monotonic() >= next_keep
                    ):
                        seq += 1
                        link.send(
                            f"KEEP {session} {seq} {(state['t_ms'] + 1500) & 0xFFFFFFFF}"
                        )
                        next_keep = time.monotonic() + 0.08
                if time.monotonic() >= until:
                    raise RuntimeError("Jog completion timeout")
                time.sleep(0.02)
            if (
                state.get("stop_cause") != "duration"
                or state.get("drive_elapsed_ms", 0) < args.duration_ms
            ):
                raise RuntimeError("Requested duration did not complete normally")
            if state.get("jogs") != before + 1:
                raise RuntimeError("Unexpected accepted-jog count")
            armed = False
        print(json.dumps(state, indent=2))
        if args.action == "jog":
            print(
                "Local stop transmission complete; physical motion/stop remains an operator observation."
            )
    finally:
        try:
            if armed:
                link.send("STOP")
        finally:
            link.close()
        if args.log:
            args.log.parent.mkdir(parents=True, exist_ok=True)
            args.log.write_text(json.dumps(link.events, indent=2) + "\n")


if __name__ == "__main__":
    main()
