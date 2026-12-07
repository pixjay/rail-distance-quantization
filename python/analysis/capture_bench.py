"""USB bench capture. Raw counts and provisional SI conversion are both retained."""

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

PROFILE = "DSO_DSOX_4g_candidate"
SCALE = 0.000122 * 9.80665  # ST DSO/DSOX +/-4 g profile, NOT confirmed chip identity
FIELDS = (
    "session_id,run_id,boot_id,sequence,t_device_us,ax_m_s2,ay_m_s2,"
    "az_m_s2,read_ok,overflow_count,ax_raw,ay_raw,az_raw"
).split(",")


def key_values(text):
    values = {}
    for item in text.split(","):
        key, separator, value = item.partition("=")
        if not separator or not key or key in values:
            raise ValueError("Invalid or duplicate metadata field")
        values[key] = value
    return values


class Protocol:
    def __init__(self, session_id, run_id, boot_id):
        self.ids = [session_id, run_id, boot_id]
        self.started = self.ended = False
        self.config = self.status = None
        self.end_status = None
        self.rows = self.failed_reads = self.gaps = 0
        self.last_sequence = -1
        self.last_time = None
        self.last_drops = 0
        self.intervals = []
        self.norms = []
        self.clipped = 0

    def accept(self, line):
        if self.ended:
            raise ValueError("Unexpected data after END")
        if line == "#READY,bench_recorder_v0.1":
            if self.started:
                raise ValueError(
                    "Device reset during capture; clocks must not be joined"
                )
            return "ready", None
        if line.startswith(("#BUSY", "#ERROR")):
            raise ValueError(
                line + "; reset the board and start a fresh output directory"
            )
        if line.startswith("#CONFIG,"):
            if self.started or self.config is not None:
                raise ValueError("Repeated configuration")
            self.config = key_values(line[8:])
            expected = {
                "profile": PROFILE,
                "who": "0x6C",
                "address": "0x6A",
                "odr_nominal_hz": "104",
                "ctrl1_xl": "0x48",
                "ctrl3_c": "0x44",
                "ctrl8_xl": "0x00",
                "raw_units": "counts",
            }
            if any(self.config.get(k) != v for k, v in expected.items()):
                raise ValueError("Unexpected sensor profile; preserve the serial log")
            return "config", None
        if line.startswith("#START,"):
            if self.started or self.config is None or line[7:] != self.ids[2]:
                raise ValueError("Invalid capture/boot acknowledgement")
            self.started = True
            return "start", None
        if line.startswith("#STATUS,"):
            if not self.started or self.status is not None:
                raise ValueError("Unexpected STATUS")
            self.status = key_values(line[8:])
            for key in (
                "samples_seen",
                "read_failures",
                "buffer_drops",
                "poll_gaps_over_20ms",
                "max_poll_gap_us",
            ):
                value = int(self.status[key])
                if value < 0:
                    raise ValueError("Negative device counter")
                self.status[key] = value
            return "status", None
        if line.startswith("#END,"):
            parts = line.split(",")
            if (
                not self.started
                or self.status is None
                or len(parts) != 3
                or parts[1] != self.ids[2]
                or parts[2] not in ("ok", "failed")
            ):
                raise ValueError("Invalid END/boot acknowledgement")
            self.ended = True
            self.end_status = parts[2]
            return "end", None
        if not line.startswith("A,") or not self.started or self.status is not None:
            raise ValueError("Unexpected serial line: " + line[:160])
        parts = line.split(",")
        if len(parts) != 8:
            raise ValueError("Malformed sample")
        sequence, timestamp, x, y, z, ok, drops = map(int, parts[1:])
        if (
            sequence <= self.last_sequence
            or timestamp < 0
            or (self.last_time is not None and timestamp <= self.last_time)
            or ok not in (0, 1)
            or drops < self.last_drops
            or any(v < -32768 or v > 32767 for v in (x, y, z))
        ):
            raise ValueError("Invalid sample clock, sequence, range, or counters")
        self.gaps += sequence - self.last_sequence - 1
        if self.last_time is not None:
            self.intervals.append(timestamp - self.last_time)
        self.last_sequence, self.last_time, self.last_drops = sequence, timestamp, drops
        self.rows += 1
        self.failed_reads += not ok
        raw = [x, y, z] if ok else ["", "", ""]
        scaled = [v * SCALE for v in (x, y, z)] if ok else [math.nan] * 3
        if ok:
            self.norms.append(math.hypot(*scaled))
            self.clipped += any(abs(v) >= 32760 for v in (x, y, z))
        return "sample", self.ids + [sequence, timestamp] + scaled + [ok, drops] + raw

    def summary(self, condition):
        issues = []
        if not self.ended:
            issues.append("Missing final END; incomplete capture")
        if not self.rows:
            issues.append("No samples recorded")
        if self.failed_reads:
            issues.append("Failed sample reads")
        if self.gaps or self.last_drops:
            issues.append("Missing sequences or software-buffer drops")
        if self.clipped:
            issues.append("Near-full-scale raw samples")
        if self.config is None or self.config.get("configuration_ok") != "1":
            issues.append("Sensor configuration not verified")
        if self.status:
            if self.status.get("reason") != "stop" or self.end_status != "ok":
                issues.append(
                    "Device stopped with failure: "
                    + self.status.get("reason", "unknown")
                )
            if self.status["read_failures"] or self.status["buffer_drops"]:
                issues.append("Device reports read failures or software-buffer drops")
            if self.status["samples_seen"] != self.rows + self.status["buffer_drops"]:
                issues.append("Final sample count does not reconcile")
            if self.status["poll_gaps_over_20ms"]:
                issues.append("Long acquisition polling gaps; sensor losses unknown")
        norm = statistics.mean(self.norms) if self.norms else None
        if (
            condition == "stationary"
            and norm is not None
            and not 0.8 * 9.80665 <= norm <= 1.2 * 9.80665
        ):
            issues.append(
                "Stationary norm outside provisional +/-20% gravity screen; check scale/profile"
            )
        return {
            "issues": issues,
            "rows": self.rows,
            "failed_read_rows": self.failed_reads,
            "missing_sequences": self.gaps,
            "near_full_scale_rows": self.clipped,
            "sample_interval_median_us": (
                statistics.median(self.intervals) if self.intervals else None
            ),
            "sample_interval_max_us": max(self.intervals) if self.intervals else None,
            "effective_sample_hz": (
                1e6 / statistics.mean(self.intervals) if self.intervals else None
            ),
            "mean_acceleration_norm_m_s2_candidate_scale": norm,
            "recorded_device_span_s": sum(self.intervals) / 1e6,
            "device_status": self.status,
            "device_configuration": self.config,
            "exact_sensor_identity_confirmed": False,
            "sensor_internal_loss_count": "unknown (FIFO bypass)",
        }


def capture(args):
    import serial  # pyserial==3.5; unit tests and --help need no serial installation

    args.out.mkdir(parents=True, exist_ok=False)  # never overwrite a previous trial
    boot = uuid.uuid4().hex
    protocol = Protocol(args.session, args.run, boot)
    manifest = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "session_id": args.session,
        "run_id": args.run,
        "boot_id": boot,
        "condition": args.condition,
        "requested_seconds": args.seconds,
        "port": args.port,
        "pyserial": serial.VERSION,
        "python": sys.version.split()[0],
        "profile": PROFILE,
        "scale_m_s2_per_count_candidate": SCALE,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "outcome": "incomplete",
        "not_a_phase_gate": True,
    }
    manifest_path = args.out / "capture.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    error = None
    try:
        with (args.out / "serial.log").open("wb") as raw, (
            args.out / "acceleration.csv"
        ).open("w", newline="") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(FIELDS)
            with serial.Serial(args.port, 115200, timeout=0.2, write_timeout=1) as port:
                port.write(b"HELLO\n")
                deadline = time.monotonic() + 10
                began = None
                stop_sent = start_sent = False
                buffer = b""
                while not protocol.ended:
                    now = time.monotonic()
                    if (
                        began is not None
                        and now - began >= args.seconds
                        and not stop_sent
                    ):
                        port.write(b"STOP\n")
                        stop_sent = True
                        deadline = now + 10
                    if now > deadline:
                        raise TimeoutError(
                            "No complete device response; preserve this trial and reset before retry"
                        )
                    chunk = port.read(max(1, min(port.in_waiting, 4096)))
                    if not chunk:
                        continue
                    raw.write(chunk)
                    raw.flush()
                    buffer += chunk
                    if len(buffer) > 8192:
                        raise ValueError("Serial line buffer exceeded 8192 bytes")
                    while b"\n" in buffer:
                        line, buffer = buffer.split(b"\n", 1)
                        line = line.rstrip(b"\r").decode("ascii")
                        kind, row = protocol.accept(line)
                        if kind == "ready" and not start_sent:
                            port.write(("START " + boot + "\n").encode("ascii"))
                            start_sent = True
                        elif kind == "start":
                            began = time.monotonic()
                            deadline = began + args.seconds + 10
                            print(
                                (
                                    "Recording; keep board stationary."
                                    if args.condition == "stationary"
                                    else "Recording; gently change board orientation on the bench."
                                ),
                                flush=True,
                            )
                        elif kind == "sample":
                            writer.writerow(row)
                    csv_file.flush()
    except (Exception, KeyboardInterrupt) as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        summary = protocol.summary(args.condition)
        if error:
            summary["issues"].append(error)
        manifest.update(summary)
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        manifest["outcome"] = (
            "needs_review"
            if summary["issues"]
            else "capture_complete_pending_physical_review"
        )
        manifest["checksums"] = {
            name: hashlib.sha256((args.out / name).read_bytes()).hexdigest()
            for name in ("serial.log", "acceleration.csv")
            if (args.out / name).exists()
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            {
                "output": str(args.out),
                "rows": protocol.rows,
                "outcome": manifest["outcome"],
                "issues": summary["issues"],
            },
            indent=2,
        )
    )
    return 2 if summary["issues"] else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--port", required=True, help="Actual Nano COM port; close Serial Monitor first"
    )
    parser.add_argument("--session", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument(
        "--condition", choices=("stationary", "orientation"), default="stationary"
    )
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or not 1 <= args.seconds <= 600:
        parser.error("--seconds must be between 1 and 600")
    if any(
        not value or len(value) > 80 or any(c in value for c in ",\r\n")
        for value in (args.session, args.run)
    ):
        parser.error(
            "session/run IDs must be 1-80 characters without commas or newlines"
        )
    try:
        return capture(args)
    except (ImportError, OSError) as exc:
        parser.exit(
            2,
            f"{exc}\nUse a fresh --out directory; install pyserial==3.5 if missing.\n",
        )


if __name__ == "__main__":
    raise SystemExit(main())
