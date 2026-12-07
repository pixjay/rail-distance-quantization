"""Reproduce one scored journey using only the recordings in this directory."""

import argparse
import csv
import statistics
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = ("Float32", "PTQ-W8A8", "QAT-W8A8", "PTQ-W4A4", "QAT-W4A4")


def rows(name):
    with (HERE / name).open(newline="") as source:
        return list(csv.DictReader(source))


def compare_firmware(predictions):
    samples = rows("acceleration.csv")
    fields = ("sequence", "timestamp_raw_ticks", "ax_raw", "ay_raw", "az_raw")
    input_text = "".join(" ".join(row[key] for key in fields) + "\n" for row in samples)
    with tempfile.TemporaryDirectory() as temp:
        program = Path(temp) / "model-replay"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                str(HERE / "replay_models.cpp"),
                "-o",
                str(program),
            ],
            check=True,
        )
        replay = subprocess.run(
            [str(program)], input=input_text, text=True, capture_output=True, check=True
        ).stdout.splitlines()
    if len(replay) != len(predictions):
        raise ValueError("Replayed window count differs from the C3 capture")
    worst = 0.0
    for line, row in zip(replay, predictions):
        start, *speeds = line.split()
        if start != row["start_us"] or len(speeds) != len(MODELS):
            raise ValueError("Replayed window differs from the C3 capture")
        worst = max(
            worst, *(abs(float(v) - float(row[m])) for v, m in zip(speeds, MODELS))
        )
    if worst > 1e-6:
        raise ValueError(f"Model replay differed by {worst:.8g} m/s")
    print(
        f"{len(samples):,} acceleration samples, {len(replay)} windows, "
        f"{len(replay) * len(MODELS)} predictions checked. Max difference {worst:.3g} m/s."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-raw",
        action="store_true",
        help="also replay the embedded models with a C++17 compiler",
    )
    args = parser.parse_args()
    predictions = rows("predictions.csv")
    if args.from_raw:
        compare_firmware(predictions)
    camera = rows("camera-reference.csv")

    def position(lo, hi):
        return statistics.median(
            float(r["mapped_x_m"]) for r in camera if lo <= float(r["sensor_s"]) <= hi
        )

    reference = position(48, 52) - position(8, 12)
    scored = [r for r in predictions if 18_000_000 <= int(r["start_us"]) < 35_000_000]
    if [int(r["start_us"]) for r in scored] != list(
        range(18_000_000, 35_000_000, 500_000)
    ):
        raise ValueError("Missing or out-of-order scoring window")
    print(
        f"Camera displacement {100 * reference:.2f} cm (34 half-second model windows)."
    )
    print(
        f"{'Model':<12} {'Estimate (cm)':>14} {'Error (cm)':>13} {'Abs. error (%)':>16}"
    )
    for model in MODELS:
        estimate = sum(0.5 * max(0, float(r[model])) for r in scored)
        error = estimate - reference
        print(
            f"{model:<12} {100 * estimate:14.2f} {100 * error:+13.2f} {100 * abs(error) / reference:16.2f}"
        )


if __name__ == "__main__":
    main()
