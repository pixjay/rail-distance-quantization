"""Evaluate a frozen r06 candidate once after output-blind reserved reference review."""

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from phase02_capture_expectations import expectations
from phase02_models import mlp_predict, transform


def load(path):
    return json.loads(path.read_text())


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_freeze(base, plan, freeze_path, session_name):
    if (
        plan.get("purpose") != "coverage-reserved"
        or plan.get("profile") != "fresh-battery-coverage"
        or not plan.get("reserved_accuracy_sealed")
    ):
        raise ValueError("Preassigned sealed reserved collection required")
    frozen = load(freeze_path)
    if (
        frozen.get("purpose") != "r06-reserved-confirmation"
        or frozen.get("reserved_session") != session_name
    ):
        raise ValueError("Frozen candidate and reserved session identity required")
    root = base.parents[3]
    for name, expected in frozen["files"].items():
        path = (root / name).resolve()
        path.relative_to(root.resolve())
        if digest(path) != expected:
            raise ValueError("Frozen artifact changed: " + name)
    checkpoint = (base / frozen["checkpoint"]).resolve()
    checkpoint.relative_to(base.resolve())
    if str(checkpoint.relative_to(root)) not in frozen["files"]:
        raise ValueError("Checkpoint must have a frozen hash")
    return checkpoint


def verify_reserved_identity(base, frozen):
    seal_path = base / frozen["reserved_identity"]
    seal = load(seal_path)
    if (
        not seal.get("reserved_accuracy_sealed")
        or seal["session"] != frozen["reserved_session"]
    ):
        raise ValueError("Reserved identity mismatch")
    for name, expected in seal["session_files_sha256"].items():
        path = (base / seal["session"] / name).resolve()
        path.relative_to((base / seal["session"]).resolve())
        if digest(path) != expected:
            raise ValueError("Reserved source changed: " + name)
    if digest(Path(seal["video_path"])) != seal["video_sha256"]:
        raise ValueError("Reserved video changed")
    return seal


def metrics(moving, stationary, key):
    if not moving or not stationary:
        raise ValueError("Moving and stationary observations required")
    relative = [abs(r[key] - r["reference_m"]) / abs(r["reference_m"]) for r in moving]
    result = dict(
        journeys=len(moving),
        mean_absolute_relative_error=float(np.mean(relative)),
        max_absolute_relative_error=max(relative),
        mean_absolute_error_m=float(
            np.mean([abs(r[key] - r["reference_m"]) for r in moving])
        ),
        max_stationary_10s_false_distance_m=max(r[key] for r in stationary),
    )
    if all("reference_scenario_m" in r for r in moving):
        sensitivity = []
        for r in moving:
            distance, uncertainty, predicted = (
                r["reference_m"],
                r["reference_scenario_m"],
                r[key],
            )
            if not 0 <= uncertainty < distance:
                raise ValueError(
                    "Finite positive reference-scenario endpoints required"
                )
            endpoints = [distance - uncertainty, distance + uncertainty]
            errors = [abs(predicted - endpoint) / endpoint for endpoint in endpoints]
            sensitivity.append(
                [
                    0.0 if endpoints[0] <= predicted <= endpoints[1] else min(errors),
                    max(errors),
                ]
            )
        result["mean_relative_error_under_engineering_reference_scenario"] = np.mean(
            sensitivity, axis=0
        ).tolist()
    result["nominal_targets_met"] = (
        result["mean_absolute_relative_error"] <= 0.1
        and result["max_stationary_10s_false_distance_m"] <= 0.05
    )
    result["complete_planned_matrix"] = len(moving) == 9 and len(stationary) == 6
    result["confirmation_gate_passed"] = (
        result["nominal_targets_met"] and result["complete_planned_matrix"]
    )
    return result


def run(base, session, reference, video, out, freeze):
    plan = load(session / "plan.json")
    frozen = load(freeze)
    checkpoint = validate_freeze(base, plan, freeze, session.name)
    verify_reserved_identity(base, frozen)
    membership = load(checkpoint.parent / "plan-before-fitting.json")
    if (
        session.name
        in membership["training_sessions"] + membership["validation_sessions"]
    ):
        raise ValueError(
            "Previously fitted/selected sessions cannot be fresh confirmation"
        )
    manifest = load(session / "session.json")
    if (
        not manifest.get("acquisition_complete")
        or len(manifest["runs"]) != 11
        or not all(r["passed"] for r in manifest["runs"])
    ):
        raise ValueError("Complete successful batch required")
    refs = load(reference / "native-reference-review.json")
    native = read(reference / "native-reference.csv")
    optical = load(video / "optical-review.json")
    if (
        not optical["all_primary_associate"]
        or not optical["all_sensitivities_associate"]
    ):
        raise ValueError("Missing optical association")
    if optical["source"]["sha256"] != digest(
        Path(
            optical["source"]["original_path"]
            if "original_path" in optical["source"]
            else optical["source"]["path"]
        )
    ):
        raise ValueError("Changed video source")
    with np.load(checkpoint) as z:
        parameters = [z["p" + str(i)] for i in range(6)]
        mean, scale = z["feature_mean"], z["feature_scale"]
    with np.load(
        base / "model-comparison-context-r04/mlp-7-checkpoint.npz"
    ) as original:
        np.testing.assert_array_equal(mean, original["feature_mean"])
        np.testing.assert_array_equal(scale, original["feature_scale"])
    # Finish reference/stationarity decisions before computing new-model predictions.
    qualified = {}
    exclusions = []
    for item in refs["runs"]:
        if not item.get("conditional_reference_allocation_passed"):
            exclusions.append(
                dict(
                    run=item["run"],
                    reason="Reference allocation/support failed",
                    reference=item,
                )
            )
            continue
        clock = next(r for r in optical["runs"] if r["run"] == item["run"])["results"][
            "0.75-0.35"
        ]
        if (
            not clock["valid_sensor_observation_interval_s"][0] < 5
            or not clock["valid_sensor_observation_interval_s"][1] > 55
        ):
            raise ValueError("Native reference outside verified optical domain")
        rows = [r for r in native if r["run"] == item["run"]]
        if not all(r["supported"] == "True" for r in rows) or any(
            int(b["pts"]) - int(a["pts"]) != 1 for a, b in zip(rows, rows[1:])
        ):
            raise ValueError("Native reference gaps/unsupported frames")
        start = np.median(
            [float(r["mapped_x_m"]) for r in rows if 8 <= float(r["sensor_s"]) <= 12]
        )
        end = np.median(
            [float(r["mapped_x_m"]) for r in rows if 48 <= float(r["sensor_s"]) <= 52]
        )
        movement = [
            float(r["sensor_s"])
            for r in rows
            if start + 0.003 < float(r["mapped_x_m"]) < end - 0.003
        ]
        if not movement or min(movement) < 18 or max(movement) > 35:
            exclusions.append(
                dict(run=item["run"], reason="Movement outside18..35s screen")
            )
            continue
        qualified[item["run"]] = dict(
            item, movement_band_sensor_s=[min(movement), max(movement)]
        )
    tracked = read(video / "clip-01/tracked-feature-and-led.csv")
    times = np.array([float(r["video_pts_s"]) for r in tracked])
    controls = {}
    for name in ("pre-control", "post-control"):
        clock = next(r for r in optical["runs"] if r["run"] == name)["results"][
            "0.75-0.35"
        ]
        if (
            not clock["valid_sensor_observation_interval_s"][0] < 20
            or not clock["valid_sensor_observation_interval_s"][1] > 50
        ):
            raise ValueError("Stationary intervals outside verified optical domain")
        sensor = (times - clock["offset_s"]) / clock["scale"]
        selected = [
            row for row, keep in zip(tracked, (sensor >= 20) & (sensor <= 50)) if keep
        ]
        if (
            not selected
            or any(not r["F01_x_px"] or not r["F01_y_px"] for r in selected)
            or any(
                int(b["pts"]) - int(a["pts"]) != 1
                for a, b in zip(selected, selected[1:])
            )
        ):
            raise ValueError("Incomplete stationary video support")
        ranges = [
            float(np.ptp([float(r["F01_" + axis + "_px"]) for r in selected]))
            for axis in ("x", "y")
        ]
        controls[name] = dict(
            pixel_ranges_xy=ranges,
            supported=bool(max(ranges) <= 3),
            truth="Parked control with observed pixel stability; not certified zero-motion uncertainty",
        )
        if not controls[name]["supported"]:
            raise ValueError("Control does not pass stationary pixel screen")
    out.mkdir(parents=True, exist_ok=False)
    save(
        out / "reference-decisions-before-predictions.json",
        dict(
            qualified=qualified,
            exclusions=exclusions,
            controls=controls,
            candidate_freeze=frozen,
            final_test=False,
        ),
    )
    shutil.copy2(__file__, out / "evaluation-source.py")
    moving = []
    stationary = []
    all_windows = []
    for entry in manifest["runs"]:
        name = entry["run"]
        capture = session / name / "capture/nano"
        expected = expectations(base, capture)
        prediction = mlp_predict(
            parameters, transform(expected["features"], mean, scale)
        )
        old = expected["predictions"][:, 0]
        starts = expected["start_us"]
        for i in range(len(starts)):
            all_windows.append(
                dict(
                    run=name,
                    start_us=int(starts[i]),
                    baseline_r04_speed_m_s=float(old[i]),
                    candidate_speed_m_s=float(prediction[i]),
                )
            )
        if name in qualified:
            keep = (starts >= 18000000) & (starts < 35000000)
            if keep.sum() != 34:
                raise ValueError("Missing complete moving inference coverage")
            item = qualified[name]
            moving.append(
                dict(
                    run=name,
                    step=int(name.split("-")[1]),
                    reference_m=item["corrected_displacement_m"],
                    reference_scenario_m=item["total_conditional_reference_scenario_m"],
                    baseline_r04_m=float(np.maximum(old[keep], 0).sum() * 0.5),
                    candidate_r06_m=float(np.maximum(prediction[keep], 0).sum() * 0.5),
                    candidate_signed_integral_m=float(prediction[keep].sum() * 0.5),
                    movement_band_sensor_s=item["movement_band_sensor_s"],
                )
            )
        elif name in controls:
            for start in (20, 30, 40):
                keep = (starts >= start * 1000000) & (starts < (start + 10) * 1000000)
                if keep.sum() != 20:
                    raise ValueError("Missing complete stationary coverage")
                stationary.append(
                    dict(
                        run=name,
                        start_s=start,
                        baseline_r04_m=float(np.maximum(old[keep], 0).sum() * 0.5),
                        candidate_r06_m=float(
                            np.maximum(prediction[keep], 0).sum() * 0.5
                        ),
                    )
                )
    validate_freeze(base, plan, freeze, session.name)
    verify_reserved_identity(base, frozen)
    result = dict(
        scope="Fresh same-day development confirmation only; candidate host-only, C3 remains r02",
        candidate=frozen["candidate"],
        checkpoint_sha256=digest(checkpoint),
        moving=moving,
        exclusions=exclusions,
        stationary=stationary,
        controls=controls,
        baseline=metrics(moving, stationary, "baseline_r04_m"),
        candidate_metrics=metrics(moving, stationary, "candidate_r06_m"),
        candidate_training_changed=False,
        final_test=False,
        device_changed=False,
        new_quantization_results=False,
        no_device_commands_sent=True,
    )
    save(out / "result.json", result)
    with (out / "all-window-predictions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_windows[0]))
        writer.writeheader()
        writer.writerows(all_windows)
    save(
        out / "input-sha256.json",
        {
            str(p): digest(p)
            for p in [
                checkpoint,
                session / "plan.json",
                session / "session.json",
                reference / "native-reference-review.json",
                reference / "native-reference.csv",
                video / "optical-review.json",
                freeze,
            ]
        },
    )
    print(
        json.dumps(
            dict(baseline=result["baseline"], candidate=result["candidate_metrics"]),
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "session", "reference", "video", "out", "freeze"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    run(
        *(
            getattr(args, name).resolve()
            for name in ("base", "session", "reference", "video", "out", "freeze")
        )
    )


if __name__ == "__main__":
    main()
