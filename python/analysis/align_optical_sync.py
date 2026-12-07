"""Fit a provisional video/sensor map with independent middle pulse checks."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def finite(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Non-finite optical observation")
    return result


def integer(value):
    result = int(value)
    if str(result) != str(value) or result < 0:
        raise ValueError("Expected a nonnegative decimal integer")
    return result


def fit_alignment(sensor_rows, video_rows, tick_numerator_us, tick_denominator):
    """Use first/last six edges only. Middle edges never influence coefficients.

    Intervals are retained as observations, not asserted photon/exposure bounds.
    """
    n = len(sensor_rows)
    if n < 18 or n % 6 or len(video_rows) != n:
        raise ValueError(
            "Need matching complete triple-pulse groups, including an independent middle group"
        )
    numerator, denominator = finite(tick_numerator_us), finite(tick_denominator)
    if numerator <= 0 or denominator <= 0:
        raise ValueError("Sensor tick scale must be positive")
    scale = numerator / denominator / 1e6
    sensor_intervals, video_intervals = [], []
    identity = tuple(sensor_rows[0][key] for key in ("session_id", "run_id", "boot_id"))
    for i, (sensor, video) in enumerate(zip(sensor_rows, video_rows)):
        if (
            tuple(sensor[key] for key in ("session_id", "run_id", "boot_id"))
            != identity
            or integer(sensor["event_sequence"]) != i
            or integer(video["event_sequence"]) != i
            or integer(sensor["level"]) != (1 if i % 2 == 0 else 0)
            or integer(video["level"]) != integer(sensor["level"])
        ):
            raise ValueError("Mismatched event identity, sequence or level")
        first, last = [
            integer(sensor[key])
            for key in ("sensor_before_unwrapped_ticks", "sensor_after_unwrapped_ticks")
        ]
        if not 0 < last - first <= 4096:
            raise ValueError("Invalid sensor-counter observation interval")
        previous, current = [
            finite(video[key])
            for key in ("previous_frame_pts_s", "first_new_state_frame_pts_s")
        ]
        if previous < 0 or current <= previous:
            raise ValueError("Invalid video threshold transition interval")
        a, b = first * scale, last * scale
        if i and (a <= sensor_intervals[-1][1] or previous <= video_intervals[-1][1]):
            raise ValueError("Event intervals regress or overlap")
        sensor_intervals.append((a, b))
        video_intervals.append((previous, current))
    sensor_intervals, video_intervals = np.asarray(sensor_intervals), np.asarray(
        video_intervals
    )
    x, y = sensor_intervals.mean(axis=1), video_intervals.mean(axis=1)
    fit_indices = np.r_[0:6, n - 6 : n]
    check_indices = np.arange(6, n - 6)
    # Center the fit for numerical stability; check observations are withheld.
    center_x, center_y = x[fit_indices].mean(), y[fit_indices].mean()
    dx = x[fit_indices] - center_x
    variance = float(dx @ dx)
    if variance <= 1e-12:
        raise ValueError("Degenerate sensor time span")
    slope = float(dx @ (y[fit_indices] - center_y) / variance)
    offset = float(center_y - slope * center_x)
    if slope <= 0:
        raise ValueError("Video/sensor mapping reverses time")
    prediction = offset + slope * x
    residuals = y - prediction
    rows = []
    for i in range(n):
        low, high = offset + slope * sensor_intervals[i]
        vl, vh = video_intervals[i]
        # A descriptive interval gap only. Read/latch and exposure latencies
        # mean that these observed intervals are not guaranteed physical bounds.
        gap = max(0.0, float(vl - high), float(low - vh))
        rows.append(
            {
                "event_sequence": i,
                "level": int(sensor_rows[i]["level"]),
                "role": "fit" if i in fit_indices else "check",
                "sensor_observation_interval_s": sensor_intervals[i].tolist(),
                "video_threshold_interval_s": video_intervals[i].tolist(),
                "predicted_video_midpoint_s": float(prediction[i]),
                "residual_video_minus_prediction_s": float(residuals[i]),
                "mapped_observation_interval_gap_s": gap,
            }
        )
    return {
        "status": "provisional_parked_optical_alignment",
        "optical_synchronization_accepted": False,
        "identity": list(identity),
        "formula": "video_pts_s = offset_s + scale * candidate_sensor_time_s",
        "offset_s": offset,
        "scale": slope,
        "sensor_tick_numerator_us": numerator,
        "sensor_tick_denominator": denominator,
        "valid_sensor_observation_interval_s": [
            float(sensor_intervals[0, 0]),
            float(sensor_intervals[-1, 1]),
        ],
        "fit_event_sequences": fit_indices.tolist(),
        "check_event_sequences": check_indices.tolist(),
        "fit_max_abs_residual_s": float(np.max(np.abs(residuals[fit_indices]))),
        "check_max_abs_residual_s": float(np.max(np.abs(residuals[check_indices]))),
        "check_rms_residual_s": float(np.sqrt(np.mean(residuals[check_indices] ** 2))),
        "check_max_observation_interval_gap_s": max(
            rows[i]["mapped_observation_interval_gap_s"] for i in check_indices
        ),
        "events": rows,
        "limitations": [
            "Midpoints are explicit fit conventions, not measured photon or exposure timestamps.",
            "Observed threshold/read intervals do not constitute a complete timing uncertainty bound.",
            "No empirical MCU correction, host-arrival fit, trajectory or distance labels are generated.",
            "One parked run does not verify moving visibility, rolling shutter, spatial calibration or repeatability.",
            "No mapping is validated outside the recorded optical-event span.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensor-events", type=Path, required=True)
    parser.add_argument("--video-events", type=Path, required=True)
    parser.add_argument("--capture-manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        manifest = json.loads(args.capture_manifest.read_text())
        if (
            manifest["issues"]
            or manifest["device_status"]["ok"] != 1
            or manifest["device_configuration"]["sync_protocol"] != "optical_edges_v0.1"
        ):
            raise ValueError("Use a successful verified optical capture")
        expected = manifest["checksums"]["optical-sync.csv"]
        if hashlib.sha256(args.sensor_events.read_bytes()).hexdigest() != expected:
            raise ValueError("Optical event CSV differs from capture checksum")
        with args.sensor_events.open(newline="") as f:
            sensor = list(csv.DictReader(f))
        with args.video_events.open(newline="") as f:
            video = list(csv.DictReader(f))
        report = fit_alignment(
            sensor,
            video,
            manifest["timestamp_tick_numerator_us"],
            manifest["timestamp_tick_denominator"],
        )
        if report["identity"] != [
            manifest["session_id"],
            manifest["run_id"],
            manifest["boot_id"],
        ]:
            raise ValueError("Event identity differs from capture manifest")
        report["sources"] = {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (args.sensor_events, args.video_events, args.capture_manifest)
        }
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "alignment.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "status",
                    "offset_s",
                    "scale",
                    "check_max_abs_residual_s",
                    "check_rms_residual_s",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
