"""Evaluate all frozen final variants only after both seals and blind reference decisions."""

import csv
import json
from pathlib import Path

import numpy as np
from amended_assessment_gate_r05 import check_freeze, pair_paths, require_pair
from evaluate_r06_confirmation import metrics
from final_test_r16 import DEVICE_MODELS, RUNS, digest, load, save
from phase02_capture_expectations import expectations
from phase02_models import transform
from phase02_qat import forward
from precision_confirmation import reference_quality


def interval_observations(native, starts, values):
    t = np.array([float(r["sensor_s"]) for r in native])
    x = np.array([float(r["mapped_x_m"]) for r in native])
    if (
        not len(t)
        or np.any(np.diff(t) <= 0)
        or not np.isfinite(t).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("Ordered supported native reference required")
    selected = [
        (int(s), float(v)) for s, v in zip(starts, values) if 18000000 <= s < 35000000
    ]
    if len(selected) != 34 or t[0] > 18 or t[-1] < 35:
        raise ValueError("Complete fixed moving intervals required")
    rows = []
    accumulated = 0
    origin = float(np.interp(18, t, x))
    for start, speed in selected:
        lo = start / 1e6
        hi = lo + 0.5
        reference = float(np.interp(hi, t, x) - np.interp(lo, t, x))
        distance = max(speed, 0) * 0.5
        accumulated += distance
        rows.append(
            dict(
                start_us=start,
                reference_interval_distance_m=reference,
                reference_mean_speed_m_s=reference / 0.5,
                signed_speed_m_s=speed,
                accumulated_speed_m_s=max(speed, 0),
                interval_distance_error_m=distance - reference,
                cumulative_estimate_from18_m=accumulated,
                cumulative_reference_from18_m=float(np.interp(hi, t, x)) - origin,
                cumulative_error_m=accumulated - (float(np.interp(hi, t, x)) - origin),
            )
        )
    return rows


def evaluate_pair(base, freeze, out):
    f = check_freeze(freeze)
    seals = require_pair(base, freeze)
    quality = {}
    for record in seals:
        paths = pair_paths(base, record["slot"])
        q = reference_quality(paths["qualification"], paths["video"])
        q["final_test"] = False
        q["amended_evaluation"] = True
        quality[record["slot"]] = q
    out.mkdir(exist_ok=False)
    save(out / "reference-decisions-before-predictions.json", quality)
    if not all(q["complete_reference_matrix"] for q in quality.values()):
        save(
            out / "result.json",
            dict(
                status="incomplete_reference_quality",
                accuracy_evaluated=False,
                no_model_values_accessed=True,
                quality=quality,
            ),
        )
        return
    root = Path(f["root"])
    sessions = []
    device_checks = []
    # No prediction values or features of final data are opened before the gate above.
    for record in seals:
        slot = record["slot"]
        session = Path(record["session_path"])
        paths = pair_paths(base, slot)
        q = quality[slot]
        xs = []
        windows = []
        slices = {}
        with (paths["qualification"] / "native-reference.csv").open() as stream:
            native = list(csv.DictReader(stream))
        for entry in RUNS:
            name = entry["run"]
            raw = expectations(base, session / name / "capture/nano")
            offset = len(windows)
            xs.extend(raw["features"])
            windows.extend(dict(run=name, start_us=int(s)) for s in raw["start_us"])
            slices[name] = slice(offset, len(windows))
        x = np.array(xs, np.float32)
        results = []
        predictions = {}
        interval_rows = []
        for spec in f["models"]:
            with np.load(root / spec["checkpoint"]) as z:
                params = [z["p" + str(i)] for i in range(6)]
                normalized = transform(x, z["feature_mean"], z["feature_scale"])
            speed = forward(
                params,
                normalized,
                spec["weight_bits"],
                spec["activation_bits"],
                spec["weight_scales"],
                spec["ranges"],
            )[0]
            if not np.isfinite(speed).all():
                results.append(
                    dict(
                        model=spec["id"],
                        available=False,
                        reason="Nonfinite frozen-model output",
                        session_targets_met=False,
                    )
                )
                continue
            predictions[spec["id"]] = speed
            moving = []
            stationary = []
            model_intervals = []
            for name, part in slices.items():
                starts = np.array([r["start_us"] for r in windows[part]])
                values = speed[part]
                if name in q["qualified"]:
                    item = q["qualified"][name]
                    mask = (starts >= 18000000) & (starts < 35000000)
                    if mask.sum() != 34:
                        raise ValueError("Missing moving output coverage")
                    moving.append(
                        dict(
                            run=name,
                            reference_m=item["corrected_displacement_m"],
                            reference_scenario_m=item[
                                "total_conditional_reference_scenario_m"
                            ],
                            estimate_m=float(np.maximum(values[mask], 0).sum() * 0.5),
                            signed_integral_m=float(values[mask].sum() * 0.5),
                        )
                    )
                    intervals = interval_observations(
                        [r for r in native if r["run"] == name], starts, values
                    )
                    for r in intervals:
                        r.update(model=spec["id"], run=name, slot=slot)
                    model_intervals.extend(intervals)
                    interval_rows.extend(intervals)
                else:
                    for start in (20, 30, 40):
                        mask = (starts >= start * 1000000) & (
                            starts < (start + 10) * 1000000
                        )
                        if mask.sum() != 20:
                            raise ValueError("Missing stationary output coverage")
                        stationary.append(
                            dict(
                                run=name,
                                start_s=start,
                                estimate_m=float(
                                    np.maximum(values[mask], 0).sum() * 0.5
                                ),
                            )
                        )
            measured = metrics(moving, stationary, "estimate_m")
            constant = max(0, f["constant_training_speed_m_s"]) * 17
            constant_mae = float(
                np.mean([abs(constant - r["reference_m"]) for r in moving])
            )
            measured["moving_mae_below_training_constant"] = (
                measured["mean_absolute_error_m"] < constant_mae
            )
            errors = np.array(
                [
                    r["accumulated_speed_m_s"] - r["reference_mean_speed_m_s"]
                    for r in model_intervals
                ]
            )
            measured.update(
                interval_speed_mae_m_s=float(np.mean(abs(errors))),
                interval_speed_rmse_m_s=float(np.sqrt(np.mean(errors**2))),
                interval_speed_bias_m_s=float(np.mean(errors)),
                mean_signed_journey_error_m=float(
                    np.mean([r["estimate_m"] - r["reference_m"] for r in moving])
                ),
            )
            measured["by_step_descriptive"] = {
                str(step): dict(
                    journeys=3,
                    mean_absolute_relative_error=float(
                        np.mean(
                            [
                                abs(r["estimate_m"] - r["reference_m"])
                                / r["reference_m"]
                                for r in moving
                                if int(r["run"].split("-")[1]) == step
                            ]
                        )
                    ),
                    mean_signed_error_m=float(
                        np.mean(
                            [
                                r["estimate_m"] - r["reference_m"]
                                for r in moving
                                if int(r["run"].split("-")[1]) == step
                            ]
                        )
                    ),
                )
                for step in (1, 2, 3)
            }
            results.append(
                dict(
                    model=spec["id"],
                    available=True,
                    metrics=measured,
                    constant_baseline_mae_m=constant_mae,
                    moving=moving,
                    stationary=stationary,
                    session_targets_met=bool(
                        measured["confirmation_gate_passed"]
                        and measured["moving_mae_below_training_constant"]
                    ),
                )
            )
        folder = out / slot
        folder.mkdir()
        np.savez(folder / "all-window-predictions.npz", **predictions)
        save(folder / "windows.json", windows)
        save(
            folder / "result.json",
            dict(
                models=results,
                final_test=False,
                amended_evaluation=True,
                no_fitting_or_selection=True,
            ),
        )
        with (folder / "interval-results.csv").open("x", newline="") as stream:
            fields = (
                list(interval_rows[0])
                if interval_rows
                else ["slot", "run", "model", "start_us"]
            )
            w = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            w.writeheader()
            w.writerows(interval_rows)
        # Numeric device checks are deliberately deferred until this post-seal stage.
        import sys

        project = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(project / "tools"))
        from inference_client import OUTPUT, parse_prediction
        from r07_mqtt_capture_checks import summarize

        for entry in RUNS:
            name = entry["run"]
            part = slices[name]
            starts = [r["start_us"] for r in windows[part]]
            cap = load(session / name / "capture/result.json")
            events = [
                json.loads(l)
                for l in (session / name / "capture/inference/events.jsonl")
                .read_text()
                .splitlines()
            ]
            observed = {}
            failures = []
            maximum = 0
            for event in events:
                if event["topic"] != OUTPUT + "/data":
                    continue
                try:
                    row = parse_prediction(event["payload"])
                    if row["token"] != cap["token"] or row["start_us"] in observed:
                        raise ValueError("Device identity/duplicate error")
                    observed[row["start_us"]] = row
                except ValueError as error:
                    failures.append(str(error))
            if set(observed) != set(starts):
                failures.append("Incomplete numeric device matrix")
            if not failures:
                for i, start in enumerate(starts):
                    for model in DEVICE_MODELS:
                        if model not in predictions:
                            failures.append("Unavailable host reference " + model)
                            continue
                        value = float(predictions[model][part][i])
                        error = abs(observed[start]["speeds"][model] - value)
                        maximum = max(maximum, error)
                        if error > 0.0001 + 0.0001 * abs(value):
                            failures.append("Numeric device mismatch " + model)
            device_checks.append(
                dict(
                    slot=slot,
                    run=name,
                    passed=not failures,
                    failures=failures,
                    max_difference_m_s=maximum if not failures else None,
                    model_outputs=len(observed) * 5,
                )
            )
        sessions.append(dict(slot=slot, session=record["session"], models=results))
    combined = []
    for spec in f["models"]:
        selected = [
            next(r for r in s["models"] if r["model"] == spec["id"]) for s in sessions
        ]
        available = all(r["available"] for r in selected)
        row = dict(
            model=spec["id"],
            available_both_sessions=available,
            both_sessions_targets_met=all(r["session_targets_met"] for r in selected),
        )
        if available:
            row.update(
                per_session_mean_relative_errors=[
                    r["metrics"]["mean_absolute_relative_error"] for r in selected
                ],
                two_session_mean_relative_error=float(
                    np.mean(
                        [r["metrics"]["mean_absolute_relative_error"] for r in selected]
                    )
                ),
                worst_stationary_10s_m=max(
                    r["metrics"]["max_stationary_10s_false_distance_m"]
                    for r in selected
                ),
            )
        combined.append(row)
    check_freeze(freeze)
    require_pair(base, freeze)
    save(
        out / "result.json",
        dict(
            status="complete_amended_final_evaluation",
            final_test=False,
            amended_evaluation=True,
            both_groups_membership_amended=True,
            original_whole_session_rule_met=False,
            per_group_source_video_counts=[3, 2],
            sessions=sessions,
            combined=combined,
            device_numeric_checks=device_checks,
            no_training_calibration_or_selection=True,
            session_groups=2,
            statistical_confidence_interval_established=False,
            engineering_scenarios_are_not_confidence_intervals=True,
            interval_positions="Linear interpolation only between valid consecutive native frames; no unsupported-frame repair",
            journey_primary_reference="Median8..12 to median48..52, unchanged; interval traces are supplementary",
        ),
    )
