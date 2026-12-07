"""Final-test raw/MQTT acquisition; model values remain unopened. No motor commands."""

import argparse
import json
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from inference_client import OUTPUT, Broker
from nano_control import prepare
from nano_info_retry import NanoLink
from r07_combined_control import Link as MotorLink
from r07_mqtt_capture_checks import runtime, summarize
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "analysis"))
from final_test_r16 import check_freeze, digest, opaque_prediction, save, window_starts


def collect(args):
    if not args.execute:
        print(
            json.dumps(
                dict(
                    final_test=True,
                    model_values_unopened=True,
                    ir_commands=False,
                    seconds=60,
                    condition=args.condition,
                ),
                indent=2,
            )
        )
        return 0
    frozen = check_freeze(args.freeze)
    args.out.mkdir(parents=True, exist_ok=False)
    b = Broker(PROJECT, args.out / "inference")
    result = dict(
        passed=False,
        final_test=True,
        no_model_values_accessed=True,
        freeze_sha256=digest(args.freeze),
        physical_reference_pending=True,
    )
    child = None
    nano = None
    private = None
    try:
        motor = MotorLink()
        try:
            motor.open()
            result["firmware_identity"] = motor.wait(
                lambda s: s.get("link") and s.get("mode") == "IDLE"
            )
        finally:
            motor.close()
        initial = b.connect()
        if initial.get("input_prefix") != "brickscout/quantization/pilot-01":
            raise ValueError("Physical Nano input required")
        config = json.loads((PROJECT / "local/mqtt/connection.json").read_text())
        if config["topic_prefix"] != "brickscout/quantization/pilot-01":
            raise ValueError("Physical recorder topic required")
        nano = NanoLink()
        nano.open()
        result["nano_preparation"] = prepare(nano)
        result["nano_events"] = list(nano.events)
        nano.close()
        nano = None
        token = b.arm(60000)
        result["token"] = token
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=PROJECT / "local/mqtt",
            prefix="final-recorder-",
            suffix=".json",
            delete=False,
        ) as stream:
            private = Path(stream.name)
            json.dump(config, stream)
        private.chmod(0o600)
        cmd = [
            sys.executable,
            str(PROJECT / "analysis/capture_mqtt.py"),
            "--config",
            str(private),
            "--token",
            token,
            "--session",
            "r16-final-test",
            "--run",
            args.out.parent.name,
            "--condition",
            args.condition,
            "--seconds",
            "60",
            "--post-failure-seconds",
            "0",
            "--out",
            str(args.out / "nano"),
        ]
        with (args.out / "recorder.log").open("x") as log, tqdm(
            desc="Final raw samples", unit=" samples", disable=not sys.stderr.isatty()
        ) as bar:
            child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            until = time.monotonic() + 95
            checked = 0
            rows = 0
            while child.poll() is None:
                b.pump(0.1)
                if time.monotonic() > until:
                    raise TimeoutError("Final raw capture deadline")
                for e in b.events[checked:]:
                    runtime(e, b.boot, token)
                checked = len(b.events)
                progress = args.out / "nano/progress.json"
                if progress.exists():
                    try:
                        count = json.loads(progress.read_text()).get("rows", rows)
                        if count >= rows:
                            bar.update(count - rows)
                            rows = count
                    except json.JSONDecodeError:
                        pass
        if child.returncode:
            path = args.out / "nano/capture.json"
            details = (
                json.loads(path.read_text()).get("issues", []) if path.exists() else []
            )
            raise RuntimeError(
                "Strict final acquisition failed: "
                + str(details)
                + "; see recorder.log"
            )
        end = b.wait_state(lambda s: s["token"] == token and s["phase"] == 4, 10)
        b.drain()
        raw = json.loads((args.out / "nano/capture.json").read_text())
        starts = window_starts(args.out / "nano")
        observed = set()
        for e in b.events:
            if e["topic"] != OUTPUT + "/data":
                continue
            if e["retained"]:
                raise ValueError("Retained prediction metadata")
            row = opaque_prediction(e["payload"], token)
            if row["start_us"] in observed:
                raise ValueError("Duplicate device window metadata")
            observed.add(row["start_us"])
        if (
            raw["boot_id"] != token
            or observed != set(starts)
            or end["samples"] != raw["rows"]
            or end["windows"] != len(starts)
        ):
            raise ValueError("Complete matched raw/device windows required")
        result["status_observations"] = summarize(
            b.events, b.boot, token, samples=raw["rows"], windows=len(starts)
        )
        check_freeze(args.freeze)
        result.update(
            passed=True,
            samples=raw["rows"],
            windows=len(starts),
            predictions=len(starts) * 5,
            start_us=starts,
            end_state=end,
            host_model_evaluation_performed=False,
            usb_serial_logging=False,
        )
    except (Exception, KeyboardInterrupt) as error:
        result["error"] = type(error).__name__ + ": " + str(error)
    finally:
        if child and child.poll() is None:
            child.send_signal(signal.SIGINT)
            try:
                child.wait(8)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        if nano:
            result["nano_events"] = list(nano.events)
            nano.close()
        if private:
            private.unlink(missing_ok=True)
        b.close()
        save(args.out / "result.json", result)
    print(
        json.dumps(
            {
                k: result.get(k)
                for k in (
                    "passed",
                    "samples",
                    "windows",
                    "no_model_values_accessed",
                    "error",
                )
            },
            indent=2,
        ),
        flush=True,
    )
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--freeze", type=Path, required=True)
    p.add_argument("--condition", choices=("stationary", "motion"), required=True)
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    raise SystemExit(collect(a))
