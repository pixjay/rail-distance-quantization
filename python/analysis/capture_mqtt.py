"""Capture Nano raw FIFO messages over the local authenticated MQTT pilot broker."""

import argparse
import base64
import csv
import hashlib
import importlib.metadata
import json
import math
import re
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from capture_bench import SCALE
from mqtt_protocol import MQTT_FIELDS, PROFILE, SYNC_FIELDS, Protocol


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def message_record(message):
    return {
        "arrival_utc": utc_now(),
        "arrival_monotonic_ns": time.monotonic_ns(),
        "topic": message.topic,
        "qos": message.qos,
        "dup": bool(message.dup),
        "retained": bool(message.retain),
        "payload_base64": base64.b64encode(message.payload).decode("ascii"),
    }


class FailureDiagnostics:
    """Bounded raw evidence only; never calls the acquisition decoder."""

    MAX_MESSAGES = 256
    MAX_BYTES = 262144
    MAX_PAYLOAD_BYTES = 8192

    def __init__(self, folder, seconds):
        self.path = folder / "post-failure-messages.jsonl"
        self.file = None
        self.deadline = None
        self.summary = {
            "requested_seconds": seconds,
            "outcome": "not_needed",
            "accepted_samples": 0,
            "acquisition_commands_sent": 0,
            "best_effort_stop_attempted": False,
            "best_effort_stop_acknowledged": False,
            "messages": 0,
            "bytes_written": 0,
            "oversized_payloads_omitted": 0,
            "limit_hit": False,
            "authoritative_for_acquisition": False,
            "limits": {
                "messages": self.MAX_MESSAGES,
                "bytes": self.MAX_BYTES,
                "payload_bytes": self.MAX_PAYLOAD_BYTES,
            },
        }

    def begin(self):
        if self.deadline is None:
            self.summary["started_at"] = utc_now()
            self.deadline = time.monotonic() + self.summary["requested_seconds"]
            self.summary["outcome"] = (
                "observing" if self.summary["requested_seconds"] else "disabled"
            )

    def record(self, message):
        if (
            self.deadline is None
            or time.monotonic() >= self.deadline
            or self.summary["limit_hit"]
        ):
            return
        if len(message.payload) > self.MAX_PAYLOAD_BYTES:
            record = {
                "arrival_utc": utc_now(),
                "arrival_monotonic_ns": time.monotonic_ns(),
                "topic": message.topic,
                "qos": message.qos,
                "dup": bool(message.dup),
                "retained": bool(message.retain),
                "payload_bytes": len(message.payload),
                "payload_omitted": "oversized diagnostic frame",
            }
            self.summary["oversized_payloads_omitted"] += 1
        else:
            record = message_record(message)
        line = json.dumps(record) + "\n"
        size = len(line.encode("utf-8"))
        if (
            self.summary["messages"] >= self.MAX_MESSAGES
            or self.summary["bytes_written"] + size > self.MAX_BYTES
        ):
            self.summary["limit_hit"] = True
            return
        if self.file is None:
            self.file = self.path.open("x")
        self.file.write(line)
        self.file.flush()
        self.summary["messages"] += 1
        self.summary["bytes_written"] += size
        if self.summary["messages"] == self.MAX_MESSAGES:
            self.summary["limit_hit"] = True

    def close(self):
        if self.file is not None:
            self.file.close()
        if self.deadline is not None:
            self.summary["finished_at"] = utc_now()


def capture(args):
    import paho.mqtt.client as mqtt

    config = json.loads(args.config.read_text())
    host = args.host or config["broker_host_from_this_computer"]
    port = config["port"]
    prefix = config["topic_prefix"]
    if config["tls"]:
        raise ValueError(
            "This local pilot configuration uses plaintext MQTT; TLS requires explicit certificate configuration"
        )
    if not re.fullmatch(r"brickscout/quantization/[a-zA-Z0-9_-]{1,60}", prefix):
        raise ValueError("Invalid configured topic prefix")
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError("Invalid broker port")
    args.out.mkdir(parents=True, exist_ok=False)
    token = getattr(args, "token", None) or uuid.uuid4().hex
    if not re.fullmatch(r"[0-9a-f]{32}", token):
        raise ValueError("Capture token must be 32 lowercase hexadecimal characters")
    duration_ms = round(args.seconds * 1000)
    protocol = Protocol(args.session, args.run, token, duration_ms)
    manifest = {
        "started_at": utc_now(),
        "session_id": args.session,
        "run_id": args.run,
        "boot_id": token,
        "boot_id_convention": "host capture token; not an authenticated physical boot identity",
        "condition": args.condition,
        "requested_seconds": args.seconds,
        "transport": "MQTT 3.1.1 QoS 1, clean session; no automatic reconnect",
        "broker_host": host,
        "broker_port": port,
        "tls": False,
        "topic_prefix": prefix,
        "python": sys.version.split()[0],
        "paho_mqtt": importlib.metadata.version("paho-mqtt"),
        "profile": PROFILE,
        "scale_m_s2_per_count_candidate": SCALE,
        "source_sha256": {
            f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
            for f in ("capture_mqtt.py", "mqtt_protocol.py", "capture_bench.py")
        },
        "not_a_phase_gate": True,
        "outcome": "incomplete",
    }
    manifest_path = args.out / "capture.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    client = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION2,
        client_id="recorder-" + token,
        clean_session=True,
        protocol=mqtt.MQTTv311,
        reconnect_on_failure=False,
    )
    client.username_pw_set(
        config["recorder"]["username"], config["recorder"]["password"]
    )
    client.connect_timeout = 5
    client.max_queued_messages_set(16)
    state = {
        "error": None,
        "subscribed": False,
        "hello_sent": False,
        "start_sent": False,
        "csv_rows_written": 0,
        "sync_rows_written": 0,
        "last_arrival": time.monotonic(),
    }
    diagnostics = FailureDiagnostics(args.out, args.post_failure_seconds)
    interrupted = False
    progress_path = args.out / "progress.json"

    def progress():
        # The parent uses validated decoder state, never an OBS/chat timer, to
        # gate motion. Atomic replacement prevents reading a partial record.
        value = {
            "token": token,
            "started": protocol.started,
            "ended": protocol.ended,
            "error": state["error"],
            "rows": state["csv_rows_written"],
            "last_arrival_monotonic": state["last_arrival"],
            "updated_monotonic": time.monotonic(),
        }
        temporary = progress_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(value) + "\n")
        temporary.replace(progress_path)

    def fail(error):
        if state["error"] is None:
            state["error"] = error
            diagnostics.begin()

    def connect_callback(client, userdata, flags, reason, properties):
        if reason.is_failure:
            fail("Broker authentication/connection refused")
        else:
            result, _ = client.subscribe(
                [(prefix + "/data", 1), (prefix + "/status", 1)]
            )
            if result != mqtt.MQTT_ERR_SUCCESS:
                fail("Could not request subscriptions")

    def subscribe_callback(client, userdata, mid, reasons, properties):
        if len(reasons) != 2 or any(code.is_failure for code in reasons):
            fail("Broker rejected a capture subscription")
        else:
            state["subscribed"] = True

    def disconnect_callback(client, userdata, flags, reason, properties):
        if not protocol.ended:
            fail("Broker disconnected before verified END; no automatic reconnect")

    client.on_connect = connect_callback
    client.on_subscribe = subscribe_callback
    client.on_disconnect = disconnect_callback
    command_topic = prefix + "/command"

    def command(text):
        result = client.publish(command_topic, text, qos=1, retain=False)
        if result.rc != mqtt.MQTT_ERR_SUCCESS:
            raise RuntimeError("Could not queue acquisition command")
        return result

    try:
        with (args.out / "messages.jsonl").open("w") as raw, (
            args.out / "acceleration.csv"
        ).open("w", newline="") as csv_file, (args.out / "optical-sync.csv").open(
            "w", newline=""
        ) as sync_file:
            writer = csv.writer(csv_file)
            writer.writerow(MQTT_FIELDS)
            sync_writer = csv.DictWriter(sync_file, fieldnames=SYNC_FIELDS)
            sync_writer.writeheader()

            def message_callback(client, userdata, message):
                if state["error"]:
                    diagnostics.record(message)
                    return
                # Save original bytes and delivery evidence before validation or deduplication.
                raw.write(json.dumps(message_record(message)) + "\n")
                raw.flush()
                try:
                    if len(message.payload) > 8192:
                        raise ValueError("Unexpected oversized MQTT frame")
                    kind, rows = protocol.accept(
                        message.topic, message.payload, bool(message.retain)
                    )
                    if kind not in ("foreign", "control"):
                        state["last_arrival"] = time.monotonic()
                    if message.qos != 1:
                        raise ValueError(
                            "Capture message delivered without required QoS 1"
                        )
                    for row in rows:
                        writer.writerow(row)
                        state["csv_rows_written"] += 1
                    csv_file.flush()
                    if kind == "sync":
                        sync_writer.writerow(protocol.sync_events[-1])
                        state["sync_rows_written"] += 1
                        sync_file.flush()
                    if kind == "ready" and not state["start_sent"]:
                        command(f"START {token} {duration_ms}")
                        state["start_sent"] = True
                    elif kind == "begin":
                        instructions = {
                            "stationary": "Recording over MQTT; keep the board stationary.",
                            "orientation": "Recording over MQTT; gently change orientation on the bench.",
                            "motion": "Recording over MQTT; follow the run controller and its movement cue.",
                        }
                        print(instructions[args.condition], flush=True)
                except Exception as exc:
                    fail(f"{type(exc).__name__}: {exc}")

            client.on_message = message_callback
            client.connect(host, port, keepalive=15)
            deadline = time.monotonic() + args.seconds + 25
            handshake_deadline = time.monotonic() + 15
            while not protocol.ended:
                progress()
                result = client.loop(timeout=0.2)
                if result != mqtt.MQTT_ERR_SUCCESS:
                    raise ConnectionError(
                        "MQTT network loop failed; trial is incomplete"
                    )
                if state["error"]:
                    raise RuntimeError(state["error"])
                now = time.monotonic()
                if state["subscribed"] and not state["hello_sent"]:
                    command("HELLO " + token)
                    state["hello_sent"] = True
                if not protocol.started and now > handshake_deadline:
                    raise TimeoutError(
                        "Nano did not complete HELLO/START; check firmware/network and reset before retry"
                    )
                if protocol.started and now - state["last_arrival"] > 5:
                    raise TimeoutError(
                        "No current device frames for 5 seconds; preserve incomplete trial"
                    )
                if now > deadline:
                    raise TimeoutError("No verified END within capture deadline")
    except (Exception, KeyboardInterrupt) as exc:
        interrupted = isinstance(exc, KeyboardInterrupt)
        fail(f"{type(exc).__name__}: {exc}")
    finally:
        # Acquisition files/decoder are closed. Even messages received while
        # flushing the existing best-effort STOP go only to the separate trail.
        client.on_message = lambda client, userdata, message: diagnostics.record(
            message
        )
        if state["start_sent"] and not protocol.ended and client.is_connected():
            # Best effort only. Device also has its own bounded duration.
            try:
                diagnostics.summary["best_effort_stop_attempted"] = True
                info = command("STOP " + token)
                stop_deadline = time.monotonic() + 1
                while not info.is_published() and time.monotonic() < stop_deadline:
                    if client.loop(timeout=0.1) != mqtt.MQTT_ERR_SUCCESS:
                        break
                diagnostics.summary["best_effort_stop_acknowledged"] = (
                    info.is_published()
                )
            except Exception:
                pass
        if state["error"] and args.post_failure_seconds and not interrupted:
            print(
                "Acquisition failed; observing diagnostic messages only (no sample acceptance).",
                flush=True,
            )
            try:
                while (
                    time.monotonic() < diagnostics.deadline
                    and not diagnostics.summary["limit_hit"]
                ):
                    if (
                        not client.is_connected()
                        or client.loop(timeout=0.2) != mqtt.MQTT_ERR_SUCCESS
                    ):
                        diagnostics.summary["outcome"] = "broker_disconnected"
                        break
                else:
                    diagnostics.summary["outcome"] = (
                        "limit_reached"
                        if diagnostics.summary["limit_hit"]
                        else "window_complete"
                    )
            except (Exception, KeyboardInterrupt) as exc:
                diagnostics.summary["outcome"] = "observation_interrupted"
                diagnostics.summary["error"] = f"{type(exc).__name__}: {exc}"
        elif interrupted:
            diagnostics.summary["outcome"] = "interrupted"
        progress()
        diagnostics.close()
        client.on_message = None
        client.on_disconnect = None
        try:
            client.disconnect()
            client.loop(timeout=0.1)
        except Exception:
            pass
        summary = protocol.summary(args.condition)
        if state["error"]:
            summary["issues"].append(state["error"])
        manifest.update(summary)
        manifest["failure_diagnostics"] = diagnostics.summary
        manifest["csv_rows_written"] = state["csv_rows_written"]
        manifest["sync_rows_written"] = state["sync_rows_written"]
        if state["sync_rows_written"] != len(protocol.sync_events):
            manifest["issues"].append(
                "Decoded/CSV optical event counts differ after rejected frame"
            )
        if state["csv_rows_written"] != protocol.fifo.rows:
            manifest["issues"].append(
                "Decoded/CSV row counts differ after rejected frame"
            )
        manifest["finished_at"] = utc_now()
        manifest["outcome"] = (
            "needs_review"
            if manifest["issues"]
            else "capture_complete_pending_physical_review"
        )
        manifest["checksums"] = {
            name: hashlib.sha256((args.out / name).read_bytes()).hexdigest()
            for name in (
                "messages.jsonl",
                "acceleration.csv",
                "optical-sync.csv",
                "post-failure-messages.jsonl",
            )
            if (args.out / name).exists()
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            {
                "output": str(args.out),
                "rows": state["csv_rows_written"],
                "outcome": manifest["outcome"],
                "issues": manifest["issues"],
            },
            indent=2,
        )
    )
    return 2 if manifest["issues"] else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "local/mqtt/connection.json",
    )
    parser.add_argument(
        "--host", help="Override recorder endpoint; never put credentials in arguments"
    )
    parser.add_argument(
        "--token",
        help="Explicit fresh capture identity for coordinated C3 inference (32 lowercase hex)",
    )
    parser.add_argument("--session", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument(
        "--condition",
        choices=("stationary", "orientation", "motion"),
        default="stationary",
    )
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument(
        "--post-failure-seconds",
        type=float,
        default=8,
        help="Observe raw diagnostics after failure without accepting samples (0-30 s; default 8)",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.token is not None and not re.fullmatch(r"[0-9a-f]{32}", args.token):
        parser.error("--token must be 32 lowercase hexadecimal characters")
    if not math.isfinite(args.seconds) or not 1 <= args.seconds <= 600:
        parser.error("--seconds must be between 1 and 600")
    if (
        not math.isfinite(args.post_failure_seconds)
        or not 0 <= args.post_failure_seconds <= 30
    ):
        parser.error("--post-failure-seconds must be between 0 and 30")
    if any(
        not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", x) for x in (args.session, args.run)
    ):
        parser.error(
            "session/run IDs must contain 1-80 letters, digits, underscores, or hyphens"
        )
    try:
        return capture(args)
    except (ImportError, OSError, ValueError, KeyError) as exc:
        parser.exit(
            2,
            f"{type(exc).__name__}: {exc}\nUse a fresh output directory and the local project configuration.\n",
        )


if __name__ == "__main__":
    raise SystemExit(main())
