"""One operator-cued stationary capture; original firmware and strict trial unchanged."""

import argparse
import fcntl
import sys
from pathlib import Path

from collect_final_test_r16 import trial
from collect_inference_session import prompt

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "analysis"))
from final_membership_parked_retry import (
    BASE,
    CONTROL,
    DEFAULT_CONTEXT,
    check_context,
    seal_control,
)
from final_test_r16 import RUNS, digest, save, stamp


def run(args):
    c, _ = check_context(args.context)
    entry = RUNS[-1]
    print(
        "ONE parked post-control, 60 sensor seconds. Motor supply OFF. New OBS clip; frozen firmware; no moving pass.",
        flush=True,
    )
    if not args.execute:
        return 0
    with (BASE / ".interactive-collection.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if CONTROL.exists():
            raise ValueError(
                "Parked retry already exists; original evidence will not be overwritten"
            )
        battery = input(
            "Actual battery/setup changes since the supplement (or unchanged): "
        ).strip()
        if not battery or battery.lower() in ("todo", "example"):
            raise ValueError("Actual note required")
        print(
            "Park near M08; motor supply OFF; both boards on PowerCore. START NEW OBS 1080p60 and verify timer advances.",
            flush=True,
        )
        if not prompt(entry):
            return 2
        check_context(args.context)
        CONTROL.mkdir(exist_ok=False)
        meta = dict(
            purpose="session1-parked-only-continuation",
            started_utc=stamp(),
            amendment_sha256=digest(args.context),
            battery_note=battery,
            runs=[],
            acquisition_complete=False,
            no_model_values_accessed=True,
        )
        save(CONTROL / "session.json", meta)
        save(
            CONTROL / "plan.json",
            dict(
                run=entry,
                amendment_sha256=digest(args.context),
                freeze_sha256=c["core_freeze_sha256"],
                motion_authorized=False,
            ),
        )
        try:
            result = trial(
                entry, CONTROL / "post-control", BASE, Path(c["core_freeze"])
            )
            meta["runs"] = [dict(run="post-control", passed=result["passed"])]
            meta["acquisition_complete"] = result["passed"]
            print(
                "Strict raw/lifecycle checks passed. Stop/save OBS; finish copying it under /mnt/brickscout.",
                flush=True,
            )
            meta["reported_video"] = input(
                "Copied parked-control video filename (Enter to bind later): "
            ).strip()
        except BaseException as error:
            meta["error"] = type(error).__name__ + ": " + str(error)
            raise
        finally:
            meta["finished_utc"] = stamp()
            save(CONTROL / "session.json", meta)
            print("Evidence preserved:", CONTROL, flush=True)
        if meta.get("reported_video"):
            video = Path(meta["reported_video"])
            video = video if video.is_absolute() else PROJECT.parents[3] / video
            if video.is_file():
                seal_control(video, args.context)
                print(
                    "Amended source group sealed. Reference review still pending; model values unopened.",
                    flush=True,
                )
            else:
                print(
                    "Video not yet available; bind after copying. No new capture needed.",
                    flush=True,
                )
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--context", type=Path, default=DEFAULT_CONTEXT)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    try:
        raise SystemExit(run(args))
    except (ValueError, RuntimeError, OSError, EOFError) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(2)
