"""Interactive combined-C3 diagnostic batch. Default is an offline plan only."""

import argparse
import fcntl
import hashlib
import json
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from c3_ir_control import TRAIN_FIRMWARE, Link
from inference_client import OUTPUT, parse_state
from run_train_session import drive
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parents[1]
BASE = (
    PROJECT.parents[3]
    / "tests/artifacts/quantization-distance/2026-11-13-session-automation"
)


def confirmation_identity(base):
    path = base / "r03-confirmation-freeze.json"
    frozen = json.loads(path.read_text())
    if (
        frozen.get("purpose") != "r03-confirmation"
        or frozen.get("profile") != "longer-development"
    ):
        raise ValueError("Unexpected confirmation freeze")
    for name, expected in frozen["files"].items():
        source = (base / name).resolve()
        source.relative_to(base.resolve())
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError("Confirmation artifact changed: " + name)
    return dict(frozen, freeze_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def replacement_confirmation_identity(base, path):
    frozen = json.loads(path.read_text())
    if frozen.get("purpose") != "r06-reconfirmation-r02":
        raise ValueError("Expected replacement-confirmation freeze")
    root = base.resolve().parents[3]
    for name, expected in frozen["files"].items():
        source = (root / name).resolve()
        source.relative_to(root)
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError("Replacement-confirmation artifact changed: " + name)
    checkpoint = (root / frozen["checkpoint"]).resolve()
    checkpoint.relative_to(root)
    if str(checkpoint.relative_to(root)) not in frozen["files"]:
        raise ValueError("Replacement checkpoint requires a frozen hash")
    return dict(frozen, freeze_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def matrix(profile="diagnostic"):
    if profile not in ("diagnostic", "longer-development", "fresh-battery-coverage"):
        raise ValueError("Unknown batch profile")
    durations = (
        ((1, 5000), (2, 2000), (3, 2000))
        if profile == "diagnostic"
        else ((1, 8000), (2, 3500), (3, 2000))
    )
    if profile == "fresh-battery-coverage":
        durations = ((1, 6000), (2, 3000), (3, 2000))
    runs = [dict(run="pre-control", step=0, duration_ms=0)]
    for repeat in range(1, 4):
        for step, duration in durations:
            runs.append(
                dict(
                    run=f"step-{step}-repeat-{repeat}",
                    step=step,
                    duration_ms=duration,
                    baseline_samples=2200 if profile != "diagnostic" else 1600,
                )
            )
    return runs + [dict(run="post-control", step=0, duration_ms=0)]


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def guard_capture(child, folder, now=time.monotonic):
    if child.poll() is not None:
        raise RuntimeError("Capture exited; motor control stopped")
    progress = json.loads((folder / "nano/progress.json").read_text())
    if (
        progress.get("error")
        or progress.get("ended")
        or not progress.get("started")
        or now() - progress["updated_monotonic"] > 2
    ):
        raise RuntimeError("Raw acquisition is not fresh")
    # An in-progress final JSONL line is not a complete status message.
    lines = (folder / "inference/events.jsonl").read_text().splitlines(keepends=True)
    statuses = [json.loads(line) for line in lines if line.endswith("\n")]
    statuses = [event for event in statuses if event["topic"] == OUTPUT + "/status"]
    if not statuses:
        raise RuntimeError("No inference status")
    event = statuses[-1]
    state = parse_state(event["payload"])
    if (
        state["phase"] != 3
        or not state["armed"]
        or now() - event["at"] > 1.5
        or state["token"] != progress["token"]
    ):
        raise RuntimeError("Inference is not active/fresh for this raw capture")
    return progress


class Feedback:
    def __init__(self, folder):
        self.folder, self.stage = folder, "connecting / preparing Nano"
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()

    def watch(self):
        with tqdm(total=60, unit="s", desc="Capture", dynamic_ncols=True) as bar:
            started = None
            while not self.stop.wait(0.25):
                try:
                    progress = json.loads(
                        (self.folder / "nano/progress.json").read_text()
                    )
                    if progress.get("started") and started is None:
                        started = time.monotonic()
                    bar.n = min(time.monotonic() - started, 59.9) if started else 0
                    if progress.get("ended") and not progress.get("error"):
                        bar.n = 60
                    bar.set_postfix_str(
                        f"{progress.get('rows',0):,} samples | {self.stage}"
                    )
                    bar.refresh()
                except (OSError, ValueError, KeyError):
                    pass

    def close(self):
        self.stop.set()
        self.thread.join(timeout=2)


def trial(entry, out, base):
    out.mkdir()
    result = dict(
        entry, passed=False, motion_attempted=False, physical_review_pending=True
    )
    link, child, feedback = Link(TRAIN_FIRMWARE), None, None
    try:
        link.open()
        result["initial_motor_state"] = link.wait(
            lambda s: s.get("link") and s.get("mode") == "IDLE"
        )
        command = [
            sys.executable,
            "-u",
            str(PROJECT / "tools/capture_inference_control.py"),
            "--reference-base",
            str(base),
            "--out",
            str(out / "capture"),
            "--seconds",
            "60",
            "--condition",
            "motion" if entry["step"] else "stationary",
            "--execute",
        ]
        with (out / "collector.log").open("x") as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            feedback = Feedback(out / "capture")
            if entry["step"]:
                deadline = time.monotonic() + (
                    60 if entry.get("baseline_samples", 1600) > 1600 else 35
                )
                while time.monotonic() < deadline:
                    if child.poll() is not None:
                        raise RuntimeError("Capture stopped before motion")
                    progress = out / "capture/nano/progress.json"
                    if progress.exists() and json.loads(progress.read_text()).get(
                        "rows", 0
                    ) >= entry.get("baseline_samples", 1600):
                        guard_capture(child, out / "capture")
                        break
                    time.sleep(0.1)
                else:
                    raise TimeoutError("No fresh acquisition baseline; no motion sent")
                current = guard_capture(child, out / "capture")
                result["motion_baseline_rows"] = current["rows"]
                if (
                    entry.get("baseline_samples", 1600) > 1600
                    and current["rows"] > 2400
                ):
                    raise RuntimeError(
                        "Missed planned baseline start interval; no motion sent"
                    )
                feedback.stage = "MOTOR RUNNING"
                tqdm.write(
                    f"STARTING step {entry['step']}: {entry['duration_ms']/1000:g}s FWD"
                )
                result["motion_attempted"] = True
                result["motor_completion"] = drive(
                    link,
                    step=entry["step"],
                    duration=entry["duration_ms"],
                    guard=lambda: guard_capture(child, out / "capture"),
                )
                feedback.stage = "STOP transmitted; recording stationary tail"
            else:
                feedback.stage = "stationary control; keep untouched"
            child.wait(timeout=100)
            captured = json.loads((out / "capture/result.json").read_text())
            result["capture_result"] = captured
            if child.returncode or not captured["passed"]:
                detail = captured.get(
                    "error", "Strict capture/inference reconciliation failed"
                )
                raise RuntimeError(f"{detail}; see {out/'collector.log'}")
            result["passed"] = True
    except BaseException as error:
        result["error"] = type(error).__name__ + ": " + str(error)
        raise
    finally:
        try:
            sent = link.send("STOP")
            result["cleanup_state"] = link.wait(
                lambda s: s.get("mode") == "IDLE" and s.get("stops") == 5, after=sent
            )
        except Exception as error:
            result["passed"] = False
            result["cleanup_error"] = str(error)
        if child and child.poll() is None:
            child.send_signal(signal.SIGINT)
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        if feedback:
            feedback.close()
        save(out / "motor-events.json", link.events)
        link.close()
        save(out / "result.json", result)
    if not result["passed"]:
        raise RuntimeError("STOP completion unverified; batch stopped")
    return result


def prompt(entry, ask=input):
    if entry["step"]:
        print(
            "Return yellow crosspiece RIGHT edge near M02 (SECOND checker pair from left)."
        )
        print(
            "Motor supply ON; remote STOP ready. Both boards on PowerCore; OBS stays recording."
        )
    else:
        print(
            "Park near M08; motor supply OFF. Both boards on PowerCore; OBS stays recording."
        )
    answer = ask(
        "Enter = run; q = end batch; note TEXT = report exception and stop: "
    ).strip()
    if answer.lower() == "q":
        return False
    if answer:
        raise RuntimeError("Operator stopped batch: " + answer)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-base", type=Path, default=BASE)
    parser.add_argument(
        "--out",
        type=Path,
        default=BASE
        / ("combined-diagnostic-batch-" + datetime.now().strftime("%Y%m%d-%H%M%S")),
    )
    parser.add_argument(
        "--profile",
        choices=("diagnostic", "longer-development", "fresh-battery-coverage"),
        default="diagnostic",
        help="Longer provisional passes based on observed combined-firmware travel; not final tests",
    )
    parser.add_argument(
        "--purpose",
        choices=(
            "diagnostic",
            "r03-confirmation",
            "coverage-development",
            "coverage-reserved",
        ),
        default="diagnostic",
    )
    parser.add_argument(
        "--confirmation-freeze",
        type=Path,
        help="Optional r06 replacement model/reference freeze; checked before connection",
    )
    parser.add_argument(
        "--battery-note",
        default="",
        help="Local operator record: cell type, replacement timing and exceptions; no secrets",
    )
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    frozen = None
    if args.purpose == "r03-confirmation":
        if args.profile != "longer-development":
            raise ValueError("r03 confirmation requires the longer-development profile")
        frozen = confirmation_identity(args.reference_base)
    if (
        args.purpose.startswith("coverage-")
        and args.profile != "fresh-battery-coverage"
    ):
        raise ValueError("Coverage sessions require fresh-battery-coverage profile")
    if args.profile == "fresh-battery-coverage" and not args.purpose.startswith(
        "coverage-"
    ):
        raise ValueError(
            "Coverage profile requires preassigned development or reserved purpose"
        )
    if (
        args.execute
        and args.purpose.startswith("coverage-")
        and not args.battery_note.strip()
    ):
        raise ValueError(
            "Record battery type and replacement timing with --battery-note before capture"
        )
    if args.confirmation_freeze:
        if (
            args.purpose != "coverage-reserved"
            or args.profile != "fresh-battery-coverage"
        ):
            raise ValueError("Replacement freeze requires reserved coverage profile")
        frozen = replacement_confirmation_identity(
            args.reference_base, args.confirmation_freeze
        )
    runs = matrix(args.profile)
    plan = dict(
        profile=args.profile,
        purpose=args.purpose,
        candidate_freeze=frozen,
        scope=(
            "Fresh r03 development confirmation; current C3 remains r02, not final test"
            if frozen
            else "Loaded combined-C3 diagnostics, not training/validation/final labels"
        ),
        runs=runs,
        seconds_per_capture=60,
        retry=False,
        video="One continuous OBS file; analysis after batch",
        timing="Provisional bounded durations, not transferred timing qualification",
    )
    plan["battery_note"] = args.battery_note
    if args.purpose.startswith("coverage-"):
        plan["scope"] = (
            "Whole-session development data; accuracy analysis after collection"
            if args.purpose == "coverage-development"
            else "Reserved confirmation collection; no model-accuracy inspection before later candidate freeze"
        )
        plan["reserved_accuracy_sealed"] = args.purpose == "coverage-reserved"
        plan["membership_protocol"] = "fresh-battery-coverage-r01"
        plan["candidate_freeze"] = frozen
        plan["confirmation_not_yet_evaluated"] = True
    print(json.dumps(plan, indent=2))
    if not args.execute:
        return 0
    args.reference_base.mkdir(parents=True, exist_ok=True)
    with (args.reference_base / ".interactive-collection.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        args.out.mkdir(parents=True, exist_ok=False)
        save(args.out / "plan.json", plan)
        sources = {}
        public_files = set(
            subprocess.check_output(
                [
                    "git",
                    "ls-files",
                    "--cached",
                    "--others",
                    "--exclude-standard",
                    "--full-name",
                ],
                cwd=PROJECT,
                text=True,
            ).splitlines()
        )
        repo = Path(
            subprocess.check_output(
                ["git", "rev-parse", "--show-toplevel"], cwd=PROJECT, text=True
            ).strip()
        )
        for directory in ("tools", "analysis", "firmware"):
            for source in (PROJECT / directory).rglob("*"):
                if (
                    source.is_file()
                    and str(source.relative_to(repo)) in public_files
                    and source.name != "arduino_secrets.h"
                    and source.suffix in (".py", ".ino", ".h")
                    and not any(
                        part.startswith(".") or part == "__pycache__"
                        for part in source.relative_to(PROJECT).parts
                    )
                ):
                    relative = source.relative_to(PROJECT)
                    target = args.out / "source" / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, target)
                    sources[str(relative)] = hashlib.sha256(
                        source.read_bytes()
                    ).hexdigest()
        summary = dict(
            started_utc=datetime.now(timezone.utc).isoformat(),
            runs=[],
            source_sha256=sources,
            apparatus="train-r02 with C3 car; frozen camera/checkers; level track",
            power="PowerCore for both boards; separate six AAA NiMH motor battery box",
            operator="project owner",
            video_review_pending=True,
            purpose=args.purpose,
            battery_note=args.battery_note,
            reserved_accuracy_sealed=plan.get("reserved_accuracy_sealed", False),
        )
        save(args.out / "session.json", summary)
        print(
            "Start one OBS recording now. About 13 minutes of capture plus repositioning. No manual resets needed."
        )
        try:
            for index, entry in enumerate(runs, 1):
                print(
                    f"\n[{index}/{len(runs)}] {entry['run']}: step {entry['step']}, {entry['duration_ms']/1000:g}s pulse"
                )
                if not prompt(entry):
                    summary["operator_ended"] = True
                    break
                result = trial(entry, args.out / entry["run"], args.reference_base)
                summary["runs"].append(dict(run=entry["run"], passed=result["passed"]))
                save(args.out / "session.json", summary)
                print(
                    "Saved and integrity checked. Next positioning prompt follows; video analysis is deferred."
                )
            summary["acquisition_complete"] = len(summary["runs"]) == len(runs)
            print("Switch motor supply OFF. Stop/save OBS.")
            summary["reported_video"] = input(
                "OBS filename (Enter to provide later): "
            ).strip()
        except BaseException as error:
            summary["error"] = type(error).__name__ + ": " + str(error)
            print(
                "Batch stopped. Use remote STOP if needed. Preserve files; no automatic retry.",
                file=sys.stderr,
            )
            raise
        finally:
            summary["finished_utc"] = datetime.now(timezone.utc).isoformat()
            save(args.out / "session.json", summary)
            print(f"Evidence: {args.out}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (RuntimeError, ValueError, OSError, EOFError) as error:
        print(str(error), file=sys.stderr)
        sys.exit(2)
