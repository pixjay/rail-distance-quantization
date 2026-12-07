"""Offline continuation reference review and gated unchanged final numerical evaluation."""

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "analysis"))
from amended_assessment_gate_r05 import check_freeze
from s02_completion_membership_r02 import BASE


def main(args):
    check_freeze(args.freeze)
    if args.stage == "completion-reference":
        subprocess.run(
            [
                "/mnt/g/codex/brickscout-video-review-venv/bin/python",
                "-u",
                str(PROJECT / "analysis/review_s02_completion_reference_r02.py"),
            ],
            check=True,
        )
    elif args.stage == "bind-s02":
        from bind_s02_completion_reference_r02 import bind

        bind()
    else:
        from final_assessment_amended_r05 import evaluate_pair

        evaluate_pair(BASE, args.freeze, args.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("completion-reference", "bind-s02", "evaluate"))
    p.add_argument("--freeze", type=Path, default=BASE / "r16-final-freeze-r01.json")
    p.add_argument(
        "--out", type=Path, default=BASE / "r16-amended-final-assessment-r03"
    )
    main(p.parse_args())
