"""Nano/C3 capture coordination (no motor commands); dry plan unless --execute is supplied."""

import argparse
import base64
import csv
import json
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
from inference_client import (
    INPUT,
    MODELS,
    OUTPUT,
    Broker,
    parse_prediction,
    parse_state,
)
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "analysis"))
from nano_control import NanoLink, prepare
from phase02_capture_expectations import expectations, verify_references


def plan(args):
    return dict(
        execute=args.execute,
        stationary=getattr(args, "condition", "stationary") == "stationary",
        condition=getattr(args, "condition", "stationary"),
        ir_commands=False,
        mode=(
            "recorded-Nano simulator"
            if args.simulate_capture
            else "physical Nano; requires operator readiness"
        ),
        input_prefix=(
            INPUT if args.simulate_capture else "brickscout/quantization/pilot-01"
        ),
        seconds=args.seconds,
        out=str(args.out),
        steps=[
            "Verify C3 STATE v2 input profile",
            "Prepare physical Nano by guarded software reset, or subscribe isolated simulator",
            "Arm C3 for a fresh identity",
            "Record Nano HELLO/START using the same token",
            "Save raw and inference evidence",
            "Independently reconcile samples, complete windows and five model predictions",
        ],
    )


def invalidation_error(state):
    return "C3 invalidated capture: " + ", ".join(
        f"{name}={state.get(name, 'unknown')}"
        for name in (
            "phase",
            "fault",
            "last_drop",
            "rx_bytes",
            "rx_ms",
            "rx_faults",
            "samples",
            "windows",
        )
    )


def recorder_error(folder):
    """Expose saved strict-rejection reasons without weakening acquisition checks."""
    path = folder / "nano/capture.json"
    try:
        issues = json.loads(path.read_text()).get("issues", [])
        detail = "; ".join(str(issue) for issue in issues)
    except (OSError, ValueError, TypeError):
        detail = ""
    return (
        "Strict Nano recorder rejected capture"
        + (": " + detail if detail else "")
        + "; see "
        + str(folder / "recorder.log")
    )


def collect(args):
    if not args.execute:
        print(json.dumps(plan(args), indent=2))
        return 0
    args.out.mkdir(parents=True, exist_ok=False)
    b = Broker(PROJECT, args.out / "inference")
    result = dict(
        passed=False,
        plan=plan(args),
        physical_review_pending=not bool(args.simulate_capture),
    )
    process = None
    link = None
    private = None
    stop = threading.Event()
    sim_errors = []
    thread = None
    try:
        result["reference_preflight"] = verify_references(args.reference_base)
        state = b.connect()
        prefix = INPUT if args.simulate_capture else "brickscout/quantization/pilot-01"
        if state.get("version") != "v2" or state.get("input_prefix") != prefix:
            raise ValueError(
                "C3 input profile does not match this collector; regenerate/upload the explicit input profile first"
            )
        config = json.loads((PROJECT / "local/mqtt/connection.json").read_text())
        if args.simulate_capture:
            source = json.loads((args.simulate_capture / "capture.json").read_text())
            if round(source["requested_seconds"] * 1000) != round(args.seconds * 1000):
                raise ValueError("Simulator duration must match source capture")
            commands = queue.Queue()
            subscribed = threading.Event()
            b.publisher.on_message = lambda c, u, m: commands.put(
                m.payload.decode("ascii")
            )
            b.publisher.on_subscribe = lambda *unused: subscribed.set()
            b.publisher.subscribe(INPUT + "/command", 1)
            if not subscribed.wait(5):
                raise TimeoutError("Simulator subscription not acknowledged")

            def simulate():
                try:
                    hello = commands.get(timeout=15).split()
                    assert hello == ["HELLO", token]
                    frames = [
                        json.loads(line)
                        for line in (args.simulate_capture / "messages.jsonl")
                        .read_text()
                        .splitlines()
                    ]

                    def send(frame):
                        suffix = (
                            "/data" if frame["topic"].endswith("/data") else "/status"
                        )
                        text = (
                            base64.b64decode(frame["payload_base64"], validate=True)
                            .decode("ascii")
                            .replace(source["boot_id"], token)
                        )
                        b.publish(
                            b.publisher, INPUT + suffix, text, retain=frame["retained"]
                        )
                        time.sleep(0.012)

                    send(frames[0])
                    start = commands.get(timeout=15).split()
                    assert start == ["START", token, str(round(args.seconds * 1000))]
                    for frame in frames[1:]:
                        if stop.is_set():
                            return
                        send(frame)
                except Exception as error:
                    sim_errors.append(type(error).__name__ + ": " + str(error))

            config["topic_prefix"] = INPUT
        else:
            if config["topic_prefix"] != prefix:
                raise ValueError("Recorder input prefix mismatch")
            link = NanoLink()
            link.open()
            result["nano_preparation"] = prepare(link)
            result["nano_events"] = link.events
            link.close()
            link = None
        token = b.arm(round(args.seconds * 1000))
        result["token"] = token
        if args.simulate_capture:
            thread = threading.Thread(target=simulate, daemon=True)
            thread.start()
        # This private config is ignored with raw artifacts; never export its contents.
        with tempfile.NamedTemporaryFile(
            mode="w",
            prefix="inference-recorder-",
            suffix=".json",
            dir=PROJECT / "local/mqtt",
            delete=False,
        ) as private_stream:
            private = Path(private_stream.name)
            json.dump(config, private_stream)
        private.chmod(0o600)
        command = [
            sys.executable,
            str(PROJECT / "analysis/capture_mqtt.py"),
            "--config",
            str(private),
            "--token",
            token,
            "--session",
            "c3-inference-control",
            "--run",
            args.out.name,
            "--condition",
            getattr(args, "condition", "stationary"),
            "--seconds",
            str(args.seconds),
            "--post-failure-seconds",
            "0",
            "--out",
            str(args.out / "nano"),
        ]
        with (args.out / "recorder.log").open("w") as log, tqdm(
            desc="Nano samples", unit=" samples", disable=not sys.stderr.isatty()
        ) as bar:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + args.seconds + 35
            rows = 0
            while process.poll() is None:
                b.pump(0.1)
                if time.monotonic() > deadline:
                    raise TimeoutError("Coordinated capture deadline exceeded")
                if sim_errors:
                    raise RuntimeError(sim_errors[0])
                progress = args.out / "nano/progress.json"
                if progress.exists():
                    try:
                        count = json.loads(progress.read_text()).get("rows", rows)
                        if count >= rows:
                            bar.update(count - rows)
                            rows = count
                    except (ValueError, OSError):
                        pass
                for e in b.events[-3:]:
                    if e["topic"] == OUTPUT + "/status":
                        s = parse_state(e["payload"])
                        if s["token"] == token and s["phase"] == 5:
                            result["invalid_state"] = s
                            raise RuntimeError(invalidation_error(s))
            if process.returncode:
                raise RuntimeError(recorder_error(args.out))
        if thread:
            thread.join(5)
        if sim_errors:
            raise RuntimeError(sim_errors[0])
        end = b.wait_state(lambda s: s["token"] == token and s["phase"] == 4, 10)
        b.drain()
        raw = json.loads((args.out / "nano/capture.json").read_text())
        assert not raw["issues"] and raw["boot_id"] == token
        expected = expectations(args.reference_base, args.out / "nano")
        predictions = {}
        for e in b.events:
            if e["topic"] != OUTPUT + "/data":
                continue
            assert not e["retained"]
            prediction = parse_prediction(e["payload"])
            assert prediction["token"] == token
            start = prediction["start_us"]
            assert start not in predictions
            predictions[start] = prediction
        assert end["samples"] == raw["rows"] and end["windows"] == len(predictions)
        assert set(predictions) == set(map(int, expected["start_us"]))
        maximum = 0
        for i, start in enumerate(expected["start_us"]):
            for j, model in enumerate(MODELS):
                value = predictions[int(start)]["speeds"][model]
                reference = float(expected["predictions"][i, j])
                d = abs(value - reference)
                assert d <= 0.0001 + 0.0001 * abs(reference)
                maximum = max(maximum, d)
        if args.simulate_capture:

            def raw_values(path):
                with path.open() as stream:
                    return [
                        tuple(
                            row[k]
                            for k in [
                                "sequence",
                                "timestamp_raw_ticks",
                                "ax_raw",
                                "ay_raw",
                                "az_raw",
                            ]
                        )
                        for row in csv.DictReader(stream)
                    ]

            assert raw_values(args.out / "nano/acceleration.csv") == raw_values(
                args.simulate_capture / "acceleration.csv"
            )
        np.savez(
            args.out / "host-expectations.npz",
            start_us=expected["start_us"],
            predictions=expected["predictions"],
        )
        result.update(
            passed=True,
            samples=raw["rows"],
            windows=len(predictions),
            predictions=len(predictions) * 5,
            max_difference_m_s=maximum,
            model_hashes=expected["model_hashes"],
            end_state=end,
        )
    except (Exception, KeyboardInterrupt) as error:
        result["error"] = type(error).__name__ + ": " + str(error)
    finally:
        stop.set()
        if process and process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(8)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if thread:
            thread.join(5)
        if link:
            result["nano_events"] = list(link.events)
            link.close()
        if private:
            private.unlink(missing_ok=True)
        b.close()
        (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reference-base", type=Path, required=True)
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--simulate-capture", type=Path)
    p.add_argument("--execute", action="store_true")
    p.add_argument(
        "--condition",
        choices=["stationary", "orientation", "motion"],
        default="stationary",
    )
    a = p.parse_args()
    if not np.isfinite(a.seconds) or not 10 <= a.seconds <= 600:
        p.error("seconds must be 10..600")
    raise SystemExit(collect(a))
