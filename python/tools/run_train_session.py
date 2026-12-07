"""One guarded run in a continuous OBS session; position and ready between runs.

No automatic motion retries. Manual mode has a hard backup deadline; timed mode
requires a reviewed duration profile. The tool does not operate OBS itself.
"""

import argparse
import hashlib
import json
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from c3_ir_control import Link
from nano_control import NanoLink, prepare

PROJECT = Path(__file__).resolve().parents[1]


def source_hashes():
    return {
        str(f.relative_to(PROJECT)): hashlib.sha256(f.read_bytes()).hexdigest()
        for board in ("c3_ir_mqtt", "mqtt_recorder")
        for f in sorted((PROJECT / "firmware" / board).iterdir())
        if f.suffix in (".ino", ".h")
        and f.name != "arduino_secrets.h"
        and not f.name.endswith(".example.h")
    }


def qualified(profile, *, step, duration, hashes):
    if (
        profile.get("status") != "reviewed_loaded_timing"
        or profile.get("apparatus") != "train-r02"
    ):
        raise ValueError("Timed runs need a reviewed train-r02 loaded timing profile")
    if profile.get("source_sha256") != hashes or not profile.get("evidence"):
        raise ValueError(
            "Timing profile lacks evidence or belongs to different firmware"
        )
    if (
        profile.get("stop_protocol") != "combo_pwm_float"
        or profile.get("direction") != "FWD"
    ):
        raise ValueError("Timing profile direction/stop protocol differs")
    if profile.get("start_marker") != "M02" or profile.get("stop_marker") != "M12":
        raise ValueError("Timing profile must reserve the M02-to-M12 travel corridor")
    matches = [p for p in profile.get("profiles", []) if p.get("step") == step]
    if len(matches) != 1 or not isinstance(matches[0].get("max_duration_ms"), int):
        raise ValueError("No unique qualified duration for this speed")
    limit = matches[0]["max_duration_ms"]
    if not 200 <= duration <= min(limit, 30000):
        raise ValueError(
            "Requested interval exceeds the reviewed speed/duration envelope"
        )


def drive(link, **kwargs):
    try:
        return _drive(link, **kwargs)
    except BaseException:
        try:
            link.send("STOP")
        except Exception:
            pass  # The firmware lease remains independent of this host.
        raise


def _drive(link, *, step, duration, guard, now=time.monotonic, sleep=time.sleep):
    """Exactly one start; all subsequent movement publications are KEEP or STOP."""
    guard()
    state = link.wait(lambda s: s.get("link") is True and s.get("mode") == "IDLE")
    session, before, seq = state["session"], state["jogs"], state["seq"] + 1
    if len(session) != 32 or not 1 <= seq < 0xFFFFFFFF - 1024:
        raise RuntimeError("Invalid/exhausted C3 session")
    link.send(f"ARM {session} {seq} {(state['t_ms'] + 1500) & 0xFFFFFFFF}")
    state = link.wait(
        lambda s: s.get("session") == session
        and s.get("seq") == seq
        and s.get("mode") == "ARMED"
    )
    guard()
    seq += 1
    run_seq = seq
    print(
        f"STARTING TRAIN: FWD step {step}; backup STOP after {duration / 1000:g} seconds.",
        flush=True,
    )
    link.send(
        f"RUN {session} {seq} {(state['t_ms'] + 1500) & 0xFFFFFFFF} FWD {step} {duration}"
    )
    until, next_keep = now() + duration / 1000 + 5, now()
    while now() < until:
        guard()  # A failed/stalled recorder must never renew the movement lease.
        state = link.wait(lambda s: True, timeout=0.25)
        if state.get("session") != session or not state.get("link"):
            raise RuntimeError("C3 link/session changed; no automatic restart")
        if state.get("mode") == "FAULT":
            raise RuntimeError("IR fault; use the remote STOP")
        if state.get("jogs", before) > before + 1:
            raise RuntimeError("Unexpected additional C3 run")
        if state.get("jogs") == before + 1 and state.get("seq", 0) >= run_seq:
            if state.get("drive_protocol") != "single_pwm_once":
                raise RuntimeError(
                    "Wrong drive protocol; remote STOP could be overwritten"
                )
            if state.get("mode") == "IDLE" and state.get("stops") == 5:
                if state.get("stop_cause") != "duration":
                    raise RuntimeError(
                        "Run stopped early: " + str(state.get("stop_cause"))
                    )
                return state
            if (
                state.get("mode") == "STOPPING"
                and state.get("stop_cause") != "duration"
            ):
                raise RuntimeError("Run stopped early: " + str(state.get("stop_cause")))
            if state.get("mode") in ("QUEUED", "DRIVING") and now() >= next_keep:
                seq += 1
                link.send(f"KEEP {session} {seq} {(state['t_ms'] + 1500) & 0xFFFFFFFF}")
                next_keep = now() + 0.08
        sleep(0.02)
    raise RuntimeError("C3 stop completion timeout; use remote STOP")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument(
        "--membership", choices=["diagnostic", "training", "validation"], required=True
    )
    parser.add_argument(
        "--video-id",
        required=True,
        help="Same OBS clip identifier for this whole session",
    )
    parser.add_argument(
        "--obs-offset",
        help="Optional approximate mm:ss at ready; LED edges determine alignment",
    )
    parser.add_argument(
        "--mode", choices=["stationary", "manual", "timed"], required=True
    )
    parser.add_argument("--step", type=int, choices=range(1, 8), default=1)
    parser.add_argument("--duration-ms", type=int, default=2000)
    parser.add_argument("--seconds", type=int, default=90)
    parser.add_argument("--profile", type=Path)
    parser.add_argument(
        "--deployment",
        type=Path,
        required=True,
        help="Verified upload record for both boards",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Session directory; each run gets a fresh child",
    )
    parser.add_argument(
        "--ready",
        action="store_true",
        help="Operator has positioned train, OBS running, remote ready",
    )
    args = parser.parse_args()
    if not args.ready:
        parser.error("Requires a fresh recording/position ready cue")
    if not all(
        re.fullmatch(r"[A-Za-z0-9_-]{1,80}", s) for s in (args.session, args.run)
    ):
        parser.error("Use simple session/run IDs")
    if args.obs_offset is not None and not re.fullmatch(
        r"\d{1,3}:[0-5]\d", args.obs_offset
    ):
        parser.error("OBS offset must be mm:ss")
    if not 200 <= args.duration_ms <= 30000 or not 60 <= args.seconds <= 600:
        parser.error("Duration must be 200..30000 ms and capture 60..600 seconds")
    if args.mode == "manual" and args.membership != "diagnostic":
        parser.error(
            "Initial manual-stop timing trials are diagnostic, separate from training/validation"
        )
    hashes = source_hashes()
    deployment = json.loads(args.deployment.read_text())
    if (
        deployment.get("source_sha256") != hashes
        or deployment.get("both_uploads_verified") is not True
    ):
        parser.error(
            "Upload record does not verify these firmware sources on both boards"
        )
    profile = None
    if args.mode == "timed":
        if args.profile is None:
            parser.error("Timed motion requires a reviewed profile")
        profile = json.loads(args.profile.read_text())
        qualified(profile, step=args.step, duration=args.duration_ms, hashes=hashes)
    args.out.mkdir(parents=True, exist_ok=True)
    session_path = args.out / "session.json"
    session = {
        "session": args.session,
        "membership": args.membership,
        "video_id": args.video_id,
        "apparatus": "train-r02",
        "source_sha256": hashes,
    }
    if session_path.exists():
        if json.loads(session_path.read_text()) != session:
            parser.error(
                "Session video/membership/apparatus/firmware differs; use a new session"
            )
    else:
        with session_path.open("x") as f:
            f.write(json.dumps(session, indent=2) + "\n")
    folder = args.out / args.run
    folder.mkdir(exist_ok=False)
    attempt = dict(
        session,
        run=args.run,
        mode=args.mode,
        step=args.step,
        duration_ms=args.duration_ms,
        requested_seconds=args.seconds,
        obs_offset_at_ready=args.obs_offset,
        intended_start_marker="M08" if args.mode == "stationary" else "M02",
        intended_stop_marker=None if args.mode == "stationary" else "M12",
        ready_utc=datetime.now(timezone.utc).isoformat(),
        power="operator-ready setup: shared PowerCore; separate LEGO supply",
        physical_stop_verified=False,
        stage="prepared_before_commands",
        exceptions="operator reports exceptions",
    )
    attempt["host_source_sha256"] = {
        name: hashlib.sha256((PROJECT / name).read_bytes()).hexdigest()
        for name in (
            "tools/run_train_session.py",
            "tools/nano_control.py",
            "tools/c3_ir_control.py",
            "analysis/capture_mqtt.py",
            "analysis/mqtt_protocol.py",
        )
    }
    (folder / "attempt.json").write_text(json.dumps(attempt, indent=2) + "\n")
    (folder / "deployment.json").write_text(json.dumps(deployment, indent=2) + "\n")
    if profile is not None:
        (folder / "timing-profile.json").write_text(
            json.dumps(profile, indent=2) + "\n"
        )
    link, nano, process = Link(), NanoLink(), None
    result = {"completed": False, "motion_start_attempted": False}
    try:
        link.open()
        sent = link.send("STOP")
        link.wait(lambda s: s.get("mode") == "IDLE" and s.get("stops") == 5, after=sent)
        nano.open()
        result["nano_reset"] = prepare(nano)
        nano.close()
        with (folder / "capture-stdout.log").open("w") as stdout, (
            folder / "capture-stderr.log"
        ).open("w") as stderr:
            process = subprocess.Popen(
                [
                    sys.executable,
                    str(PROJECT / "analysis/capture_mqtt.py"),
                    "--session",
                    args.session,
                    "--run",
                    args.run,
                    "--condition",
                    "stationary" if args.mode == "stationary" else "motion",
                    "--seconds",
                    str(args.seconds),
                    "--out",
                    str(folder / "capture"),
                ],
                stdout=stdout,
                stderr=stderr,
            )
            progress_path = folder / "capture/progress.json"

            def guard(require_started=True):
                if process.poll() is not None:
                    if not require_started and process.returncode == 0:
                        return None  # END can finish between post-rest status checks.
                    raise RuntimeError(
                        "Recorder exited before the planned stop; no motion retry"
                    )
                if not progress_path.exists():
                    if require_started:
                        raise RuntimeError("Missing validated acquisition progress")
                    return None
                progress = json.loads(progress_path.read_text())
                age = time.monotonic() - progress["updated_monotonic"]
                if progress["error"] or age > 0.75 or progress["ended"]:
                    raise RuntimeError("Recorder failed, stalled or ended; stopping C3")
                if require_started and (
                    not progress["started"]
                    or progress["rows"] < 100
                    or time.monotonic() - progress["last_arrival_monotonic"] > 0.5
                ):
                    raise RuntimeError("No fresh validated Nano samples; stopping C3")
                return progress

            deadline = time.monotonic() + 20
            while True:
                progress = guard(False)
                if progress and progress["started"] and progress["rows"] >= 100:
                    break
                if time.monotonic() > deadline:
                    raise RuntimeError("Nano capture did not start")
                time.sleep(0.05)
            print(
                "Nano capture verified. Hold position for the stationary baseline.",
                flush=True,
            )
            baseline_until = time.monotonic() + 20
            while time.monotonic() < baseline_until:
                guard()
                time.sleep(0.05)
            if args.mode != "stationary":
                result["motion_start_attempted"] = (
                    True  # Attempted; IR reception is not observable here.
                )
                result["c3_run"] = drive(
                    link, step=args.step, duration=args.duration_ms, guard=guard
                )
                print(
                    "C3 STOP packets sent. Keep parked; acquisition continues.",
                    flush=True,
                )
            while process.poll() is None:
                # Continue checking progress; END permits normal child completion.
                if progress_path.exists():
                    progress = json.loads(progress_path.read_text())
                    if not progress.get("ended"):
                        guard(False)
                if time.monotonic() > deadline + args.seconds + 30:
                    raise RuntimeError("Recorder completion deadline exceeded")
                time.sleep(0.05)
            manifest = json.loads((folder / "capture/capture.json").read_text())
            if process.returncode or manifest.get("issues"):
                raise RuntimeError(
                    "Capture incomplete; preserve this attempt for review"
                )
            result.update(
                completed=True,
                capture_rows=manifest["csv_rows_written"],
                capture_token=manifest["boot_id"],
                verified_end=True,
                physical_stop_verified=False,
            )
    except BaseException as error:
        result["error"] = str(error)
        raise
    finally:
        try:
            sent = link.send("STOP")
            link.wait(
                lambda s: s.get("mode") == "IDLE" and s.get("stops") == 5, after=sent
            )
            result["cleanup_stop_transmitted"] = True
        except Exception as error:
            result["cleanup_stop_error"] = str(error)
        if process is not None and process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=12)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        nano.close()
        link.close()
        (folder / "nano-control-events.json").write_text(
            json.dumps(nano.events, indent=2) + "\n"
        )
        (folder / "c3-events.json").write_text(json.dumps(link.events, indent=2) + "\n")
        (folder / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        "Run saved. Keep OBS recording; reposition only after the train has stopped.",
        flush=True,
    )


if __name__ == "__main__":
    main()
