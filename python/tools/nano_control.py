"""Guarded Nano software reboot. No acceleration capture or motor command."""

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
FIRMWARE = "mqtt_recorder_v0.1.12"


class NanoLink:
    def __init__(self):
        self.settings = json.loads((PROJECT / "local/mqtt/connection.json").read_text())
        if self.settings["tls"]:
            raise RuntimeError("Use the configured local plaintext broker")
        self.prefix = self.settings["topic_prefix"]
        self.client = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2,
            client_id="nano-control-" + uuid.uuid4().hex,
            reconnect_on_failure=False,
        )
        self.client.username_pw_set(
            self.settings["recorder"]["username"], self.settings["recorder"]["password"]
        )
        self.condition = threading.Condition()
        self.messages = deque(maxlen=64)
        self.events = []
        self.ready = threading.Event()
        self.error = None
        self.client.connect_timeout = 5
        self.client.on_socket_open = lambda c, u, sock: sock.setsockopt(
            socket.IPPROTO_TCP, socket.TCP_NODELAY, 1
        )
        self.client.on_connect = self._connect
        self.client.on_subscribe = self._subscribe
        self.client.on_message = self._message

    def _connect(self, client, userdata, flags, reason, properties):
        if reason.is_failure:
            self.error = "Nano control broker connection rejected"
            self.ready.set()
        else:
            client.subscribe(self.prefix + "/status", 1)

    def _subscribe(self, client, userdata, mid, reasons, properties):
        if len(reasons) != 1 or any(r.is_failure for r in reasons):
            self.error = "Nano status subscription rejected"
        self.ready.set()

    def _message(self, client, userdata, message):
        if message.retain:
            return
        try:
            text = message.payload.decode("ascii")
        except UnicodeDecodeError:
            return
        now = time.monotonic()
        with self.condition:
            self.messages.append((now, text))
            self.events.append(
                {"host_monotonic": now, "direction": "RX", "message": text}
            )
            self.condition.notify_all()

    def open(self):
        self.client.connect(
            self.settings["broker_host_from_this_computer"], self.settings["port"], 5
        )
        self.client.loop_start()
        if not self.ready.wait(6) or self.error:
            raise RuntimeError(self.error or "Nano control subscription timed out")

    def send(self, text):
        at = time.monotonic()
        info = self.client.publish(self.prefix + "/command", text, qos=1, retain=False)
        if info.rc != mqtt.MQTT_ERR_SUCCESS:
            raise RuntimeError("Nano command publication failed")
        info.wait_for_publish(timeout=3)
        if not info.is_published():
            raise RuntimeError("Nano command not acknowledged by broker")
        self.events.append({"host_monotonic": at, "direction": "TX", "command": text})
        return at

    def wait(self, prefix, *, after=0, timeout=5):
        until = time.monotonic() + timeout
        with self.condition:
            while True:
                for received, text in reversed(self.messages):
                    if received >= after and text.startswith(prefix):
                        return text
                left = until - time.monotonic()
                if left <= 0:
                    raise RuntimeError(
                        "No matching Nano reply before timeout (expected "
                        + prefix
                        + ")"
                    )
                self.condition.wait(min(left, 0.1))

    def close(self):
        self.client.disconnect()
        self.client.loop_stop()


def prepare(link, *, discard_failed=False, now=time.monotonic, sleep=time.sleep):
    nonce = uuid.uuid4().hex
    sent = link.send("INFO " + nonce)
    reply = link.wait("INFO," + nonce + ",", after=sent).split(",")
    if len(reply) != 5 or reply[2] != FIRMWARE:
        raise RuntimeError("Unexpected Nano firmware; upload v0.1.12 first")
    if reply[3] not in ("idle", "finished"):
        raise RuntimeError("Nano capture/drain active; preserve it before resetting")
    if reply[3] == "idle":
        sent = link.send("HELLO " + nonce)
        link.wait("READY," + nonce + ",", after=sent)
        token = nonce
    else:
        token = reply[4]
        if len(token) != 32 or any(c not in "0123456789abcdef" for c in token):
            raise RuntimeError("Nano returned invalid completed-capture token")
    if discard_failed and reply[3] != "finished":
        raise RuntimeError("Failed-run discard requires an ended capture")
    # Never retry RESET: a lost ACK requires inspection, not an automatic reboot.
    sent = link.send(("RESET_FAILED " if discard_failed else "RESET ") + token)
    reset_reply = link.wait("RESETTING," + token + "," + FIRMWARE, after=sent)
    if discard_failed and "discard_failed=1" not in reset_reply.split(","):
        raise RuntimeError("Nano did not acknowledge explicit failed-buffer discard")
    fresh = uuid.uuid4().hex
    until = now() + 25
    while now() < until:
        sent = link.send("HELLO " + fresh)
        try:
            link.wait("READY," + fresh + ",", after=sent, timeout=1)
            return {
                "previous_state": reply[3],
                "reset_token": token,
                "fresh_ready_token": fresh,
                "software_reset_acknowledged": True,
                "discard_failed_requested": discard_failed,
                "reset_reply": reset_reply,
            }
        except RuntimeError:
            sleep(0.2)
    raise RuntimeError("Nano reboot acknowledged but fresh READY not received")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument(
        "--discard-failed",
        action="store_true",
        help="Explicitly abandon buffers after a failed END; preserve failure evidence first",
    )
    args = parser.parse_args()
    link = NanoLink()
    result = {}
    try:
        link.open()
        result = prepare(link, discard_failed=args.discard_failed)
        print(json.dumps(result, indent=2))
    except Exception as error:
        result["error"] = str(error)
        raise
    finally:
        link.close()
        args.log.parent.mkdir(parents=True, exist_ok=True)
        args.log.write_text(
            json.dumps({"result": result, "events": link.events}, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
