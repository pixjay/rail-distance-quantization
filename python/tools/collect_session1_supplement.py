"""Two operator-cued retakes under an explicit model-output-blind membership amendment."""

import argparse
import fcntl
import sys
from pathlib import Path

from collect_final_test_r16 import trial
from collect_inference_session import prompt

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "analysis"))
from amended_final_membership import (
    BASE,
    DEFAULT_CONTEXT,
    REPLACEMENTS,
    SUPPLEMENT,
    check_context,
    seal_supplement,
)
from final_test_r16 import RUNS, digest, save, stamp


def run(args):
    c, f = check_context(args.context)
    entries = [next(e for e in RUNS if e["run"] == name) for name in REPLACEMENTS]
    print(
        "Retake step-1-repeat-2: FWD six seconds; then parked post-control. Both captures 60 seconds. NEW OBS clip throughout; frozen firmware/models/gates.",
        flush=True,
    )
    if not args.execute:
        return 0
    with (BASE / ".interactive-collection.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        battery = input(
            "Actual battery/charge/replacement history and setup changes: "
        ).strip()
        if not battery or battery.lower() in ("todo", "example"):
            raise ValueError("Actual setup/battery note required")
        SUPPLEMENT.mkdir(exist_ok=False)
        meta = dict(
            purpose="session1-two-slot-supplement",
            started_utc=stamp(),
            amendment_sha256=digest(args.context),
            battery_note=battery,
            runs=[],
            acquisition_complete=False,
            no_model_values_accessed=True,
        )
        save(SUPPLEMENT / "session.json", meta)
        save(
            SUPPLEMENT / "plan.json",
            dict(
                purpose="session1-two-slot-supplement",
                runs=entries,
                amendment_sha256=digest(args.context),
                freeze_sha256=c["core_freeze_sha256"],
                no_model_values_accessed=True,
            ),
        )
        print(
            "START NEW OBS 1080p60; verify advancing timer, all wheels on rails, wires clear, cat excluded. Keep both boards on PowerCore and remote STOP handy.",
            flush=True,
        )
        try:
            for index, entry in enumerate(entries, 1):
                print(f"\n[{index}/2] {entry['run']}", flush=True)
                if not prompt(entry):
                    meta["operator_ended"] = True
                    break
                check_context(args.context)
                result = trial(
                    entry, SUPPLEMENT / entry["run"], BASE, Path(c["core_freeze"])
                )
                meta["runs"].append(dict(run=entry["run"], passed=result["passed"]))
                save(SUPPLEMENT / "session.json", meta)
                print(
                    "Strict raw/lifecycle checks passed. Model values remain unopened.",
                    flush=True,
                )
            meta["acquisition_complete"] = len(meta["runs"]) == 2 and all(
                r["passed"] for r in meta["runs"]
            )
            if meta["acquisition_complete"]:
                print(
                    "Motor supply OFF. Stop/save OBS and FINISH copying the clip under /mnt/brickscout.",
                    flush=True,
                )
                meta["reported_video"] = input(
                    "Saved supplemental video filename (Enter to bind later): "
                ).strip()
        except BaseException as error:
            meta["error"] = type(error).__name__ + ": " + str(error)
            raise
        finally:
            meta["finished_utc"] = stamp()
            save(SUPPLEMENT / "session.json", meta)
            print("Evidence preserved:", SUPPLEMENT, flush=True)
        if meta["acquisition_complete"] and meta.get("reported_video"):
            video = Path(meta["reported_video"])
            video = video if video.is_absolute() else PROJECT.parents[3] / video
            if video.is_file():
                seal_supplement(SUPPLEMENT, video, args.context)
                print(
                    "Amended source group sealed; values remain unopened.", flush=True
                )
            else:
                print(
                    "Video not yet available; agent will bind it after copying.",
                    flush=True,
                )
    return 0 if meta["acquisition_complete"] else 2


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
