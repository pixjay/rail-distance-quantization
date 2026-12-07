"""Train-r02 offline development preparation/comparison; never device control.

Supervision uses ADR-012's mask. Inference covers entire journeys even where
optical supervision is missing. Validation selection is development, not a test.
"""

import argparse
import csv
import hashlib
import json
import platform
import shutil
from pathlib import Path

import numpy as np
from phase02_models import (
    FEATURE_NAMES,
    features,
    fit_ridge,
    fit_scaler,
    initialize_mlp,
    integration_state,
    mlp_loss_grad,
    mlp_predict,
    position_at,
    ridge_predict,
    selection_key,
    transform,
)

WIDTH = 0.5
SEEDS = [7, 23, 2026]
ALPHAS = [0.0, 0.0001, 0.01, 1.0]


def load(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, x):
    Path(p).write_text(json.dumps(x, indent=2, allow_nan=False) + "\n")


def read(p):
    with Path(p).open(newline="") as f:
        return list(csv.DictReader(f))


def table(p, rows):
    with Path(p).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def samples(times, start, end):
    times = np.asarray(times)
    if (
        not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
        or not times[0] <= start < end <= times[-1]
    ):
        raise ValueError("Ordered in-domain sample interval required")
    a, b = np.searchsorted(times, [start, end], side="left")
    if b - a < 2:
        raise ValueError("Insufficient samples")
    return int(a), int(b)


def score(rows, parents, speed, split):
    speed = np.asarray(speed, float)
    if speed.shape != (len(rows),) or not np.isfinite(speed).all():
        raise ValueError("Finite complete predictions required")
    records = []
    for i, p in enumerate(parents):
        if p["split"] != split:
            continue
        select = np.array([int(r["parent_index"]) == i for r in rows])
        rr = [r for r, s in zip(rows, select) if s]
        duration = np.array([float(r["duration_s"]) for r in rr])
        edges = [float(r["sensor_start_s"]) for r in rr]
        if (
            not rr
            or abs(duration.sum() - (p["end_s"] - p["start_s"])) > 1e-8
            or abs(edges[0] - p["start_s"]) > 1e-8
            or any(
                abs(float(a["sensor_end_s"]) - float(b["sensor_start_s"])) > 1e-8
                for a, b in zip(rr, rr[1:])
            )
        ):
            raise ValueError(
                "Full inference coverage required, independently of supervision mask"
            )
        raw = speed[select]
        predicted = float(np.maximum(raw, 0) @ duration)
        reference = p["reference_distance_m"]
        records.append(
            dict(
                parent_id=p["parent_id"],
                run=p["run"],
                role=p["role"],
                formal_evaluation=p["formal_evaluation"],
                reference_distance_m=reference,
                predicted_distance_m=predicted,
                raw_signed_distance_m=float(raw @ duration),
                error_m=predicted - reference,
                reference_scenario_m=p["reference_scenario_m"],
                duration_s=float(duration.sum()),
            )
        )
    moving = [
        r for r in records if r["role"] == "moving_journey" and r["formal_evaluation"]
    ]
    stationary = [
        r for r in records if r["role"] == "stationary_10s" and r["formal_evaluation"]
    ]
    if not moving or not stationary:
        raise ValueError("Moving and stationary evaluation parents required")
    absolute = np.array([abs(r["error_m"]) for r in moving])
    relative = np.array([abs(r["error_m"]) / r["reference_distance_m"] for r in moving])
    sensitivity = []
    for r in moving:
        d, u, p = (
            r["reference_distance_m"],
            r["reference_scenario_m"],
            r["predicted_distance_m"],
        )
        extremes = [abs(p - x) / x for x in [d - u, d + u]]
        sensitivity.append([0 if d - u <= p <= d + u else min(extremes), max(extremes)])
    return (
        dict(
            moving_journeys=len(moving),
            stationary_intervals=len(stationary),
            independent_stationary_captures=len({r["run"] for r in stationary}),
            moving_mean_absolute_relative_error=float(relative.mean()),
            moving_mean_absolute_error_m=float(absolute.mean()),
            moving_max_absolute_error_m=float(absolute.max()),
            stationary_max_false_distance_m=max(
                r["predicted_distance_m"] for r in stationary
            ),
            moving_reference_range_error_sensitivity=np.mean(
                sensitivity, axis=0
            ).tolist(),
            complete_inference_coverage=True,
            excluded_diagnostics=sum(not r["formal_evaluation"] for r in records),
            final_test=False,
        ),
        records,
    )


def snapshot(out, stage):
    out.mkdir(exist_ok=False)
    for name in ["phase02_train_r02.py", "phase02_models.py"]:
        shutil.copy2(Path(__file__).with_name(name), out / name)
    save(
        out / "plan-before-computation.json",
        dict(
            client_date="2026-11-14",
            timezone="America/New_York",
            stage=stage,
            python=platform.python_version(),
            numpy=np.__version__,
            window_s=WIDTH,
            seeds=SEEDS,
            ridge_alphas=ALPHAS,
            epochs_max=1200,
            checkpoint_every=10,
            patience_epochs=150,
            learning_rate=0.003,
            l2=1e-5,
            features=list(FEATURE_NAMES),
            architecture=[13, 16, 16, 1],
            parent_commit="8c287b1735a5a5159681b4317f14270bd2560316",
            source_sha256={
                n: sha(out / n) for n in ["phase02_train_r02.py", "phase02_models.py"]
            },
            inference_interval_s=[18, 35],
            stationary_intervals_s=[[20, 30], [30, 40], [40, 50]],
            calibration="own earlier raw2..7secondrest",
            training_only_scaler_and_gradients=True,
            validation_used_for_development_checkpoint_selection=True,
            missing_optical_supervision_not_removed_from_inference=True,
            no_new_recording=True,
            no_device_execution=True,
            final_test=False,
        ),
    )


def prepare(base, out):
    snapshot(out, "dataset preparation")
    overlay = base / "reference-qualification-08"
    q = load(overlay / "qualification.json")
    if not q["conditional_development_reference_accepted"]:
        raise ValueError("Qualification overlay required")
    inputs = {
        str(p): sha(p)
        for p in [
            overlay / "qualification.json",
            overlay / "split-and-reference-manifest-before-model-fitting.json",
            overlay / "window-reference-qualification.csv",
            overlay / "journey-reference-qualification.json",
        ]
    }
    for n, h in load(overlay / "checksums.json").items():
        if sha(overlay / n) != h:
            raise ValueError("Changed qualification evidence")
    split = load(overlay / "split-and-reference-manifest-before-model-fitting.json")
    budgets = load(overlay / "journey-reference-qualification.json")
    windows = read(overlay / "window-reference-qualification.csv")
    sessions = split["sessions"]
    assert (
        len({s["session"] for s in sessions}) == 2
        and len({s["source_sha256"] for s in sessions}) == 2
    )
    parents = []
    captures = {}
    for session in sessions:
        membership = session["membership"]
        for member in session["members"]:
            run = member["run"]
            capture = base / session["session"] / run / "capture"
            manifest = load(capture / "capture.json")
            assert sha(capture / "capture.json") == member["capture_manifest_sha256"]
            inputs[str(capture / "capture.json")] = sha(capture / "capture.json")
            for n, h in manifest["checksums"].items():
                assert sha(capture / n) == h
                inputs[str(capture / n)] = h
            assert not manifest["issues"] and manifest["near_full_scale_rows"] == 0
            captures[membership, run] = (capture, manifest)
            if run.startswith("stationary"):
                if membership == "validation" and run == "stationary-pre-01":
                    support = load(
                        base
                        / "validation-r02-precontrol-bounded-03/bounded-review.json"
                    )["results"][1]["valid_sensor_observation_interval_s"]
                else:
                    support = load(
                        base
                        / f"{membership}-r02-video-review-01/clip-01"
                        / run
                        / "alignment-0.75-0.35/alignment.json"
                    )["valid_sensor_observation_interval_s"]
                assert support[0] < 20 and support[1] > 50
                for a in [20, 30, 40]:
                    parents.append(
                        dict(
                            parent_id=f"{membership}-{run}-{a}",
                            split=membership,
                            run=run,
                            role="stationary_10s",
                            start_s=a,
                            end_s=a + 10,
                            reference_distance_m=0.0,
                            reference_scenario_m=None,
                            formal_evaluation=True,
                            stationary_truth="Reviewedparkedcontrol;zero supervision is engineeringstationarity assumption,notcertifiedzeroerror",
                        )
                    )
            else:
                ref = next(
                    r
                    for r in budgets
                    if r["membership"] == membership and r["run"] == run
                )
                parents.append(
                    dict(
                        parent_id=f"{membership}-{run}",
                        split=membership,
                        run=run,
                        role="moving_journey",
                        start_s=18,
                        end_s=35,
                        reference_distance_m=ref["corrected_journey_displacement_m"],
                        reference_scenario_m=ref[
                            "total_conditional_reference_scenario_m"
                        ],
                        formal_evaluation=ref["conditional_journey_reference_eligible"],
                    )
                )
    save(out / "parents-and-split-before-features.json", parents)
    save(out / "verified-inputs-before-features.json", inputs)
    rows = []
    xs = []
    calibrations = []
    for (membership, run), (capture, manifest) in captures.items():
        acc = read(capture / "acceleration.csv")
        t = np.array([float(r["t_device_us"]) / 1e6 for r in acc])
        raw = np.array(
            [[int(r[f"a{axis}_raw"]) for axis in "xyz"] for r in acc], dtype=np.float32
        )
        ticks = np.array([int(r["timestamp_raw_ticks"]) for r in acc])
        assert np.all(np.diff(ticks) == 384)
        np.testing.assert_allclose(
            t,
            ticks
            * manifest["timestamp_tick_numerator_us"]
            / manifest["timestamp_tick_denominator"]
            / 1e6,
            atol=1e-12,
            rtol=0,
        )
        assert all(r["read_ok"] == "1" and r["overflow_count"] == "0" for r in acc)
        a, b = t[0] + 2, t[0] + 7
        bias = raw[(t >= a) & (t < b)].mean(axis=0)
        assert np.isfinite(bias).all()
        state = integration_state(
            t,
            -(raw[:, 0].astype(float) - float(bias[0]))
            * manifest["scale_m_s2_per_count_candidate"],
            b,
        )
        calibrations.append(
            dict(
                split=membership,
                run=run,
                sensor_interval_s=[float(a), float(b)],
                mean_raw_xyz=bias.tolist(),
                used_only_earlier_samples=True,
            )
        )
        for pi, p in enumerate(parents):
            if (p["split"], p["run"]) != (membership, run):
                continue
            for start in np.arange(p["start_s"], p["end_s"], WIDTH):
                end = float(start + WIDTH)
                lo, hi = samples(t, start, end)
                eligible = True
                reason = None
                target = 0.0
                if p["role"] == "moving_journey":
                    ref = next(
                        r
                        for r in windows
                        if r["membership"] == membership
                        and r["run"] == run
                        and float(r["window_s"]) == WIDTH
                        and abs(float(r["start_sensor_s"]) - start) < 1e-8
                    )
                    eligible = ref["conditional_development_label_qualified"] == "True"
                    reason = ref["reference_exclusion"]
                    target = (
                        float(ref["conditional_displacement_m"])
                        if ref["conditional_displacement_m"]
                        else None
                    )
                row = dict(
                    parent_index=pi,
                    parent_id=p["parent_id"],
                    split=membership,
                    run=run,
                    boot_id=manifest["boot_id"],
                    session=manifest["session_id"],
                    role=p["role"],
                    sensor_start_s=float(start),
                    sensor_end_s=end,
                    duration_s=WIDTH,
                    sample_start_row=lo,
                    sample_end_row_exclusive=hi,
                    samples=hi - lo,
                    inference_eligible=True,
                    supervision_eligible=eligible,
                    supervision_rejection=reason,
                    conditional_reference_distance_m=target if eligible else None,
                    conditional_reference_speed_m_s=(
                        target / WIDTH if eligible else None
                    ),
                    integration_distance_m=float(
                        np.diff(position_at(state, [start, end]))[0]
                    ),
                )
                rows.append(row)
                xs.append(features(raw[lo:hi], bias))
    table(out / "windows.csv", rows)
    np.save(out / "features.npy", np.stack(xs))
    save(out / "causal-prerest-calibration.json", calibrations)
    counts = []
    for membership in ["training", "validation"]:
        rr = [r for r in rows if r["split"] == membership]
        counts.append(
            dict(
                split=membership,
                inference_windows=len(rr),
                qualified_supervision_windows=sum(
                    r["supervision_eligible"] for r in rr
                ),
                qualified_moving_windows=sum(
                    r["supervision_eligible"] and r["role"] == "moving_journey"
                    for r in rr
                ),
                stationary_windows=sum(r["role"] == "stationary_10s" for r in rr),
            )
        )
    assert all(sha(p) == h for p, h in inputs.items())
    save(
        out / "preparation-summary.json",
        dict(
            counts=counts,
            parents=len(parents),
            features=list(FEATURE_NAMES),
            inference_all_windows=True,
            supervision_quality_mask_preserved=True,
            raw_inputs_unchanged=True,
            physical_reference_certified=False,
            model_fitted=False,
        ),
    )
    print(json.dumps(counts, indent=2))


def fit(dataset, out):
    snapshot(out, "model comparison")
    feature_names = load(dataset / "preparation-summary.json")["features"]
    plan = load(out / "plan-before-computation.json")
    plan.update(features=feature_names, architecture=[len(feature_names), 16, 16, 1])
    save(out / "plan-before-computation.json", plan)
    rows = read(dataset / "windows.csv")
    parents = load(dataset / "parents-and-split-before-features.json")
    x = np.load(dataset / "features.npy", allow_pickle=False)
    inputs = {str(p): sha(p) for p in dataset.iterdir() if p.is_file()}
    save(out / "dataset-hashes-before-fitting.json", inputs)
    train = np.array(
        [r["split"] == "training" and r["supervision_eligible"] == "True" for r in rows]
    )
    duration = np.array([float(r["duration_s"]) for r in rows])
    y = np.array(
        [
            (
                float(r["conditional_reference_speed_m_s"])
                if r["conditional_reference_speed_m_s"]
                else np.nan
            )
            for r in rows
        ]
    )
    assert np.isfinite(x).all() and np.isfinite(y[train]).all()
    mean, scale = fit_scaler(x[train], duration[train])
    z = transform(x, mean, scale)
    constant = float(np.average(y[train], weights=duration[train]))
    save(
        out / "training-only-preprocessing.json",
        dict(
            mean=mean.tolist(),
            scale=scale.tolist(),
            training_rows=int(train.sum()),
            feature_names=feature_names,
            train_target_speed_mean=constant,
            metadata_not_predictor_inputs=True,
        ),
    )
    candidates = []

    def retain(name, prediction, parameters=None, history=None):
        validation, scores = score(rows, parents, prediction, "validation")
        training, ts = score(rows, parents, prediction, "training")
        candidate = dict(
            candidate_id=name,
            family=name.split("-")[0],
            metrics=validation,
            training_metrics=training,
        )
        candidates.append(candidate)
        save(
            out / f"{name}-metrics.json",
            dict(candidate=candidate, validation_parents=scores, training_parents=ts),
        )
        table(
            out / f"{name}-predictions.csv",
            [
                dict(
                    **r,
                    raw_predicted_speed_m_s=float(prediction[i]),
                    predicted_forward_distance_m=float(
                        max(0, prediction[i]) * duration[i]
                    ),
                )
                for i, r in enumerate(rows)
            ],
        )
        if parameters is not None:
            np.savez(
                out / f"{name}-checkpoint.npz",
                **{f"p{i}": p for i, p in enumerate(parameters)},
                feature_mean=mean,
                feature_scale=scale,
            )
        if history is not None:
            save(out / f"{name}-history.json", history)
        return candidate

    retain("constant", np.full(len(rows), constant))
    for alpha in ALPHAS:
        parameters = fit_ridge(z[train], y[train], duration[train], alpha)
        retain(f"ridge-{alpha:g}", ridge_predict(z, parameters), [parameters])
    retain(
        "integration",
        np.array([float(r["integration_distance_m"]) for r in rows]) / duration,
    )
    for seed in SEEDS:
        p = initialize_mlp(x.shape[1], seed, constant)
        m = [np.zeros_like(a) for a in p]
        v = [np.zeros_like(a) for a in p]
        best = None
        best_key = None
        best_epoch = 0
        history = []
        for epoch in range(1201):
            if epoch % 10 == 0:
                metrics, _ = score(rows, parents, mlp_predict(p, z), "validation")
                key = selection_key(metrics)
                loss, _ = mlp_loss_grad(p, z[train], y[train], duration[train])
                history.append(
                    dict(epoch=epoch, training_loss=loss, validation=metrics)
                )
                if best_key is None or key < best_key:
                    best_key = key
                    best_epoch = epoch
                    best = [a.copy() for a in p]
                if epoch - best_epoch >= 150:
                    break
            if epoch == 1200:
                break
            _, gradient = mlp_loss_grad(p, z[train], y[train], duration[train])
            norm = np.sqrt(sum(float(np.sum(g.astype(float) ** 2)) for g in gradient))
            factor = min(1.0, 5 / max(norm, 1e-30))
            for i, g in enumerate(gradient):
                g *= factor
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                p[i] -= (
                    0.003
                    * (m[i] / (1 - 0.9 ** (epoch + 1)))
                    / (np.sqrt(v[i] / (1 - 0.999 ** (epoch + 1))) + 1e-8)
                )
                if not np.isfinite(p[i]).all():
                    raise ValueError("Nonfinite neural candidate")
        prediction = mlp_predict(best, z)
        item = retain(
            f"mlp-{seed}",
            prediction,
            best,
            dict(
                seed=seed,
                best_epoch=best_epoch,
                last_epoch=epoch,
                checkpoints=history,
                parameters=sum(a.size for a in best),
                float32_parameter_bytes=sum(a.nbytes for a in best),
            ),
        )
        with np.load(out / f"mlp-{seed}-checkpoint.npz", allow_pickle=False) as stored:
            np.testing.assert_array_equal(
                prediction,
                mlp_predict(
                    [stored[f"p{i}"] for i in range(6)],
                    transform(x, stored["feature_mean"], stored["feature_scale"]),
                ),
            )
        print(json.dumps(item), flush=True)
    selected = {
        family: min(
            (c for c in candidates if c["family"] == family),
            key=lambda c: selection_key(c["metrics"]),
        )
        for family in ["constant", "ridge", "integration", "mlp"]
    }
    neural = selected["mlp"]["metrics"]
    passed = (
        neural["moving_mean_absolute_relative_error"] <= 0.1
        and neural["stationary_max_false_distance_m"] <= 0.05
        and neural["moving_mean_absolute_error_m"]
        < selected["constant"]["metrics"]["moving_mean_absolute_error_m"]
    )
    assert all(sha(p) == h for p, h in inputs.items())
    save(
        out / "comparison-summary.json",
        dict(
            candidates=candidates,
            selected=selected,
            nominal_development_targets_met=passed,
            gate_decision="proceed" if passed else "revise development",
            validation_is_development=True,
            qualified_validation_journeys=8,
            excluded_validation_journeys=1,
            independent_validation_sessions=1,
            final_test=False,
            device_executed=False,
            physical_reference_certified=False,
            checkpoint_replay_exact=True,
            input_hashes_unchanged=True,
        ),
    )
    print(
        json.dumps(
            dict(selected=selected, nominal_development_targets_met=passed), indent=2
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "fit"])
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    (prepare if args.mode == "prepare" else fit)(
        args.input.resolve(), args.output.resolve()
    )


if __name__ == "__main__":
    main()
