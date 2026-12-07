"""Two reserved final sessions, one continuous OBS file per session. Dry plan by default."""

import argparse
import fcntl
import json
import signal
import subprocess
import sys
import time
from pathlib import Path

from collect_inference_session import Feedback, guard_capture, prompt
from r07_combined_control import Link
from run_train_session import drive
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parents[1]
BASE = (
    PROJECT.parents[3]
    / "tests/artifacts/quantization-distance/2026-11-13-session-automation"
)
sys.path.insert(0, str(PROJECT / "analysis"))
from final_test_r16 import (
    RUNS,
    SLOTS,
    check_freeze,
    digest,
    save,
    seal,
    session_name,
    stable_video_digest,
    stamp,
)


def trial(entry, out, base, freeze):
    out.mkdir()
    result = dict(
        entry, passed=False, motion_attempted=False, physical_review_pending=True
    )
    link, child, feedback = Link(), None, None
    try:
        link.open()
        result["initial_motor_state"] = link.wait(
            lambda s: s.get("link") and s.get("mode") == "IDLE"
        )
        command = [
            sys.executable,
            "-u",
            str(PROJECT / "tools/capture_final_test_r16.py"),
            "--freeze",
            str(freeze),
            "--out",
            str(out / "capture"),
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


def run(args):
    frozen = check_freeze(args.freeze)
    name = session_name(args.session, args.attempt)
    out = args.out or BASE / name
    if out.name != name or out.resolve().parent != BASE.resolve():
        raise ValueError("Output directory must use its reserved final identity")
    plan = dict(
        purpose="r16-final-test",
        final_test=True,
        slot=args.session,
        attempt=args.attempt,
        runs=RUNS,
        freeze_sha256=digest(args.freeze),
        model_values_unopened=True,
        seconds_per_capture=60,
        motion_profile="6/3/2 seconds at steps1/2/3",
        no_training_or_selection=True,
    )
    print(json.dumps(plan, indent=2), flush=True)
    if not args.execute:
        return 0
    if args.session == "s02":
        first = list(BASE.glob("r16-final-test-s01-attempt-*/session.json"))
        if not any(
            json.loads(p.read_text()).get("acquisition_complete") for p in first
        ):
            raise ValueError("Complete session s01 before the separate s02 collection")
    if (BASE / ("r16-final-" + args.session + "-seal-r01")).exists():
        raise ValueError(
            "This final slot is sealed; no replacement without a separately recorded amendment"
        )
    battery = (
        args.battery_note.strip()
        or input(
            "Motor battery type, charge/replacement timing and changes (free text): "
        ).strip()
    )
    if not battery or battery.lower() in ("todo", "example"):
        raise ValueError("Actual battery note required")
    with (BASE / ".interactive-collection.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_freeze(args.freeze)
        out.mkdir(exist_ok=False)
        save(out / "plan.json", plan)
        meta = dict(
            purpose="r16-final-test",
            final_test=True,
            slot=args.session,
            attempt=args.attempt,
            started_utc=stamp(),
            runs=[],
            no_model_values_accessed=True,
            battery_note=battery,
            apparatus="train-r02/C3 car; wire tucked per operator; operator checks every wheelset on rails, especially battery car, wire/checker clearance and cat excluded before readiness; Nano/reference mounting, level track, camera/checkers unchanged",
            power="Both boards PowerCore; motor supply per control/moving prompts",
            operator="project owner",
            acquisition_complete=False,
            reported_video="",
        )
        save(out / "session.json", meta)
        print(
            "START OBS NOW: NEW 1080p60 recording. Verify its timer is advancing; ALL wheelsets are on the rails, especially the battery car; wire loops clear checker faces in camera view; keep the cat away from the track/camera view for the ENTIRE session. Keep OBS running through every prompt.",
            flush=True,
        )
        print(
            "No manual board reset or chat cue is needed. Model values stay unopened until both sessions are sealed.",
            flush=True,
        )
        try:
            for i, entry in enumerate(RUNS, 1):
                print(
                    f"\n[{i}/11] {entry['run']}: step {entry['step']}, {entry['duration_ms']/1000:g} s",
                    flush=True,
                )
                if not prompt(entry):
                    meta["operator_ended"] = True
                    break
                check_freeze(args.freeze)
                observed = trial(entry, out / entry["run"], BASE, args.freeze)
                meta["runs"].append(dict(run=entry["run"], passed=observed["passed"]))
                save(out / "session.json", meta)
                print(
                    "Raw/lifecycle metadata complete. Model values remain unopened; follow the next positioning prompt.",
                    flush=True,
                )
            meta["acquisition_complete"] = len(meta["runs"]) == 11
            if meta["acquisition_complete"]:
                print(
                    "Motor supply OFF. Stop/save OBS and copy the complete clip under /mnt/brickscout.",
                    flush=True,
                )
                meta["reported_video"] = input(
                    "Saved OBS filename AFTER the copy is complete (Enter to bind/seal later): "
                ).strip()
            else:
                print(
                    "Incomplete attempt preserved. Do not substitute selected runs into a later final session.",
                    flush=True,
                )
        except BaseException as error:
            meta["error"] = type(error).__name__ + ": " + str(error)
            raise
        finally:
            meta["finished_utc"] = stamp()
            save(out / "session.json", meta)
            print("Saved final attempt:", out, flush=True)
        if meta["acquisition_complete"] and meta["reported_video"]:
            video = Path(meta["reported_video"])
            video = video if video.is_absolute() else PROJECT.parents[3] / video
            if video.is_file():
                meta["video_sha256"] = stable_video_digest(video)
                save(out / "session.json", meta)
                record = seal(BASE, out, args.freeze, video)
                print(
                    "SEALED:",
                    record["session"],
                    "; accuracy still unopened",
                    flush=True,
                )
            else:
                print(
                    "Raw collection complete; video not yet available. Use seal_final_test.py after copying it.",
                    flush=True,
                )
    return 0 if meta["acquisition_complete"] else 2


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--session", choices=SLOTS, required=True)
    p.add_argument("--attempt", type=int, default=1)
    p.add_argument("--out", type=Path)
    p.add_argument("--freeze", type=Path, default=BASE / "r16-final-freeze-r01.json")
    p.add_argument("--battery-note", default="")
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    try:
        raise SystemExit(run(a))
    except (ValueError, RuntimeError, OSError, EOFError) as e:
        print(str(e), file=sys.stderr)
        raise SystemExit(2)
