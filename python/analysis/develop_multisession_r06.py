"""Bounded host-only r06 additional-session development; frozen deployment is never updated."""

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from diagnose_cross_session import evaluate, matrix
from phase02_capture_expectations import verify_references
from phase02_models import mlp_loss_grad, mlp_predict, transform


def load(path):
    return json.loads(path.read_text())


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def disjoint(training, validation):
    if set(training) & set(validation):
        raise ValueError("Whole sessions must remain disjoint")


def camera_speeds(rows, starts):
    if not rows or any(str(r["supported"]) != "True" for r in rows):
        raise ValueError("Supported native reference required")
    pts = np.array([int(r["pts"]) for r in rows])
    times = np.array([float(r["sensor_s"]) for r in rows])
    positions = np.array([float(r["mapped_x_m"]) for r in rows])
    starts = np.asarray(starts)
    if (
        not np.isfinite(times).all()
        or not np.isfinite(positions).all()
        or np.any(np.diff(pts) != 1)
        or np.any(np.diff(times) <= 0)
        or not times[0] <= starts.min() < starts.max() + 0.5 <= times[-1]
    ):
        raise ValueError("Consecutive supported brackets; no extrapolation or filling")
    return (
        np.interp(starts + 0.5, times, positions) - np.interp(starts, times, positions)
    ) / 0.5


def selection_key(groups):
    values = list(groups.values())
    return (
        max(0.0, max(v["max_stationary_10s_false_distance_m"] for v in values) - 0.05),
        max(v["mean_absolute_relative_error"] for v in values),
        float(np.mean([v["mean_absolute_relative_error"] for v in values])),
        float(
            np.mean(
                [
                    np.mean(
                        [
                            abs(p["error_m"])
                            for p in v["parents"]
                            if p["role"] == "moving"
                        ]
                    )
                    for v in values
                ]
            )
        ),
    )


def run(base, out, protocol):
    reference_hashes = verify_references(base)
    train_sessions = [
        "train-r02-auto-training-r02",
        "combined-diagnostic-batch-20261115-121854",
        "combined-diagnostic-batch-20261115-131537",
        "combined-diagnostic-batch-20261116-131924",
    ]
    val_sessions = [
        "train-r02-auto-validation-r02",
        "combined-diagnostic-batch-20261115-114719",
    ]
    disjoint(train_sessions, val_sessions)
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(protocol, out / "protocol-before-fitting.md")
    shutil.copy2(__file__, out / "development-source.py")
    save(
        out / "plan-before-fitting.json",
        dict(
            training_sessions=train_sessions,
            validation_sessions=val_sessions,
            reserved_session="combined-diagnostic-batch-20261116-134207",
            reserved_accuracy_unexamined=True,
            new_reference_revision="ADR016 anchored development overlay",
            source_protocol_sha256=digest(protocol),
            frozen_reference_hashes=reference_hashes,
            seeds=[7, 23, 2026],
            steps_max=600,
            learning_rate=0.0003,
            l2=0.00001,
            gradient_norm_clip=5,
            checkpoint_every=10,
            patience_steps=150,
            feature_order="52 original features; current plus3 previous halfsecond windows",
            scaler="unchanged original training-only",
            checkpoint="r04 mlp7",
            whole_session_split=True,
            all_data_previously_reviewed=True,
            final_test=False,
            no_device_commands=True,
        ),
    )
    dataset = base / "model-dataset-context-r04"
    for name, expected in load(dataset / "checksums-r04.json").items():
        if digest(dataset / name) != expected:
            raise ValueError("Original dataset changed: " + name)
    metadata = read(dataset / "windows.csv")
    x = np.load(dataset / "features.npy")
    original_parents = load(dataset / "parents-and-split-before-features.json")
    mask = np.array(
        [
            r["split"] == "training" and r["supervision_eligible"] == "True"
            for r in metadata
        ]
    )
    train_x = [row for row in x[mask]]
    train_y = [
        float(r["conditional_reference_speed_m_s"])
        for r, keep in zip(metadata, mask)
        if keep
    ]
    counts = {train_sessions[0]: int(mask.sum())}
    original_validation_ids = np.flatnonzero(
        [r["split"] == "validation" for r in metadata]
    )
    validation = {"original-validation": dict(x=x[original_validation_ids], parents=[])}
    for parent in original_parents:
        if parent["split"] != "validation" or not parent["formal_evaluation"]:
            continue
        indices = [
            j
            for j, i in enumerate(original_validation_ids)
            if metadata[i]["parent_id"] == parent["parent_id"]
        ]
        validation["original-validation"]["parents"].append(
            dict(
                run=parent["run"],
                role="moving" if parent["role"] == "moving_journey" else "stationary",
                reference_m=parent["reference_distance_m"],
                start_s=parent["start_s"],
                end_s=parent["end_s"],
                indices=indices,
            )
        )
    sources = {
        str(dataset / name): digest(dataset / name)
        for name in [
            "features.npy",
            "windows.csv",
            "parents-and-split-before-features.json",
        ]
    }
    for session, qualifier, interval, role in [
        (
            train_sessions[1],
            "combined-diagnostic-qualification-r02",
            (18, 35),
            "training",
        ),
        (
            val_sessions[1],
            "combined-diagnostic-qualification-r01",
            (10, 25),
            "validation",
        ),
        (
            train_sessions[2],
            "combined-diagnostic-qualification-r03",
            (18, 35),
            "training",
        ),
        (
            train_sessions[3],
            "coverage-development-qualification-anchor-r01",
            (18, 35),
            "training",
        ),
    ]:
        native_path = base / qualifier / "native-reference.csv"
        reference_path = base / qualifier / "native-reference-review.json"
        native = read(native_path)
        qualified = {
            r["run"]: r
            for r in load(reference_path)["runs"]
            if r.get("conditional_reference_allocation_passed")
        }
        sources.update(
            {
                str(native_path): digest(native_path),
                str(reference_path): digest(reference_path),
            }
        )
        parts = []
        parents = []
        number = 0
        for member in load(base / session / "session.json")["runs"]:
            name = member["run"]
            control = name in ("pre-control", "post-control")
            if not control and name not in qualified:
                continue
            definitions = (
                [(a, a + 10, "stationary", 0.0) for a in (20, 30, 40)]
                if control
                else [
                    (
                        interval[0],
                        interval[1],
                        "moving",
                        qualified[name]["corrected_displacement_m"],
                    )
                ]
            )
            starts = np.array(
                sorted(
                    {
                        start
                        for a, b, _, _ in definitions
                        for start in np.arange(a, b, 0.5)
                    }
                )
            )
            capture = base / session / name / "capture/nano"
            manifest = load(capture / "capture.json")
            if (
                manifest["issues"]
                or manifest["near_full_scale_rows"]
                or digest(capture / "acceleration.csv")
                != manifest["checksums"]["acceleration.csv"]
            ):
                raise ValueError("Invalid raw capture")
            acc = read(capture / "acceleration.csv")
            ticks = np.array([int(r["timestamp_raw_ticks"]) for r in acc])
            if not np.all(np.diff(ticks) == 384):
                raise ValueError("Raw sensor-clock gap")
            times = np.array([float(r["t_device_us"]) / 1e6 for r in acc])
            raw = np.array(
                [[int(r["a" + axis + "_raw"]) for axis in "xyz"] for r in acc],
                np.float32,
            )
            current, _ = matrix(times, raw, starts)
            if role == "training":
                target = (
                    np.zeros(len(starts))
                    if control
                    else camera_speeds([r for r in native if r["run"] == name], starts)
                )
                train_x.extend(current)
                train_y.extend(target)
                number += len(starts)
            else:
                offset = len(parts)
                parts.extend(current)
                for a, b, kind, D in definitions:
                    ids = (
                        np.flatnonzero((starts >= a) & (starts < b)) + offset
                    ).tolist()
                    parents.append(
                        dict(
                            run=name,
                            role=kind,
                            reference_m=D,
                            start_s=a,
                            end_s=b,
                            indices=ids,
                        )
                    )
            sources[str(capture / "acceleration.csv")] = digest(
                capture / "acceleration.csv"
            )
        if role == "training":
            counts[session] = number
        else:
            validation["short-batch-validation"] = dict(
                x=np.array(parts), parents=parents
            )
    train_x = np.array(train_x, np.float32)
    train_y = np.array(train_y, np.float32)
    if counts != {
        train_sessions[0]: 381,
        train_sessions[1]: 426,
        train_sessions[2]: 426,
        train_sessions[3]: 426,
    }:
        raise ValueError("Unexpected training membership")
    checkpoint = base / "model-comparison-context-r04/mlp-7-checkpoint.npz"
    with np.load(checkpoint) as z:
        mean, scale = z["feature_mean"], z["feature_scale"]
        initial = [z["p" + str(i)].copy() for i in range(6)]
    tx = transform(train_x, mean, scale)
    duration = np.full(len(tx), 0.5)
    for group in validation.values():
        group["z"] = transform(group["x"], mean, scale)
    np.savez(out / "training-data.npz", features=train_x, target_speed_m_s=train_y)
    save(
        out / "dataset-before-fitting.json",
        dict(
            training_counts=counts,
            training_rows=len(tx),
            validation={
                k: dict(rows=len(v["x"]), parents=v["parents"])
                for k, v in validation.items()
            },
            sources=sources,
            original_exclusions_preserved=True,
        ),
    )

    def metrics(parameters):
        return {
            name: evaluate(v["parents"], mlp_predict(parameters, v["z"]))
            for name, v in validation.items()
        }

    baseline = metrics(initial)
    results = [
        dict(
            candidate="frozen-r04",
            metrics=baseline,
            key=list(selection_key(baseline)),
            host_only=False,
        )
    ]
    save(out / "frozen-baseline.json", results[0])
    for seed in [7, 23, 2026]:
        parameters = [p.copy() for p in initial]
        rng = np.random.default_rng(seed)
        for i in (0, 2, 4):
            parameters[i] += rng.normal(
                0,
                0.001 * np.sqrt(np.mean(parameters[i].astype(float) ** 2)),
                parameters[i].shape,
            ).astype(np.float32)
        momentum = [np.zeros_like(p) for p in parameters]
        variance = [np.zeros_like(p) for p in parameters]
        best = None
        best_key = None
        best_epoch = 0
        history = []
        for epoch in range(601):
            if epoch % 10 == 0:
                measured = metrics(parameters)
                key = selection_key(measured)
                loss, _ = mlp_loss_grad(parameters, tx, train_y, duration)
                history.append(
                    dict(
                        epoch=epoch, training_loss=loss, key=list(key), metrics=measured
                    )
                )
                if best_key is None or key < best_key:
                    best_key = key
                    best_epoch = epoch
                    best = [p.copy() for p in parameters]
                if epoch - best_epoch >= 150:
                    break
            if epoch == 600:
                break
            _, gradients = mlp_loss_grad(parameters, tx, train_y, duration)
            norm = np.sqrt(sum(float(np.sum(g.astype(float) ** 2)) for g in gradients))
            factor = min(1.0, 5 / max(norm, 1e-30))
            for i, g in enumerate(gradients):
                g *= factor
                momentum[i] = 0.9 * momentum[i] + 0.1 * g
                variance[i] = 0.999 * variance[i] + 0.001 * g * g
                parameters[i] -= (
                    0.0003
                    * (momentum[i] / (1 - 0.9 ** (epoch + 1)))
                    / (np.sqrt(variance[i] / (1 - 0.999 ** (epoch + 1))) + 1e-8)
                )
                if not np.isfinite(parameters[i]).all():
                    raise ValueError("Nonfinite candidate")
        file = out / f"seed-{seed}-checkpoint.npz"
        np.savez(
            file,
            **{"p" + str(i): p for i, p in enumerate(best)},
            feature_mean=mean,
            feature_scale=scale,
        )
        with np.load(file) as stored:
            for group in validation.values():
                np.testing.assert_array_equal(
                    mlp_predict(best, group["z"]),
                    mlp_predict(
                        [stored["p" + str(i)] for i in range(6)],
                        transform(
                            group["x"], stored["feature_mean"], stored["feature_scale"]
                        ),
                    ),
                )
        result = dict(
            candidate=f"r06-seed-{seed}",
            seed=seed,
            best_epoch=best_epoch,
            last_epoch=epoch,
            key=list(best_key),
            metrics=metrics(best),
            checkpoint_sha256=digest(file),
            host_only=True,
        )
        save(out / f"seed-{seed}-history.json", history)
        save(out / f"seed-{seed}-result.json", result)
        results.append(result)
        print(
            result["candidate"],
            {
                k: round(v["mean_absolute_relative_error"] * 100, 3)
                for k, v in result["metrics"].items()
            },
            flush=True,
        )
    selected = min(results, key=lambda r: tuple(r["key"]))
    passed = all(
        v["mean_absolute_relative_error"] <= 0.1
        and v["max_stationary_10s_false_distance_m"] <= 0.05
        for v in selected["metrics"].values()
    )
    if verify_references(base) != reference_hashes or any(
        digest(Path(path)) != sha for path, sha in sources.items()
    ):
        raise ValueError("Original evidence changed")
    summary = dict(
        revision="r06-additional-session",
        fresh_high_speed_confirmation_required=True,
        prior_r03_confirmation_reused_as_training=True,
        candidates=results,
        selected_candidate=selected["candidate"],
        selected_host_only=selected["host_only"],
        provisional_development_gate_passed=passed,
        independent_new_session_required=True,
        quantization_reused=False,
        device_changed=False,
        final_test=False,
        original_references_unchanged=True,
    )
    save(out / "summary.json", summary)
    save(
        out / "checksums.json",
        {
            str(p.relative_to(out)): digest(p)
            for p in out.rglob("*")
            if p.is_file() and p.name != "checksums.json"
        },
    )
    print(
        json.dumps(
            dict(selected_candidate=selected["candidate"], gate_passed=passed), indent=2
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    args = parser.parse_args()
    run(args.base.resolve(), args.out.resolve(), args.protocol.resolve())


if __name__ == "__main__":
    main()
