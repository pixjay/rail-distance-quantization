"""Offline frozen-model diagnosis. No fitting, acquisition or deployment changes."""

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from phase02_capture_expectations import verify_references
from phase02_models import features, mlp_predict, transform


def load(path):
    return json.loads(path.read_text())


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def matrix(times, raw, starts, calibration=(2, 7)):
    """Own-run calibration must precede every history window; no boundary filling."""
    times, raw, starts = (
        np.asarray(times),
        np.asarray(raw, np.float32),
        np.asarray(starts),
    )
    if (
        times.ndim != 1
        or len(times) < 2
        or raw.shape != (len(times), 3)
        or not np.isfinite(raw).all()
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("Finite ordered XYZ samples required")
    if starts.ndim != 1 or not len(starts) or not np.isfinite(starts).all():
        raise ValueError("Finite inference starts required")
    a, b = times[0] + calibration[0], times[0] + calibration[1]
    if not times[0] <= a < b < starts.min() - 1.5 or starts.max() + 0.5 > times[-1]:
        raise ValueError(
            "Calibration must finish before all feature history; inference must be in-domain"
        )
    selected = (times >= a) & (times < b)
    if selected.sum() < 2:
        raise ValueError("Incomplete calibration")
    bias = raw[selected].mean(axis=0)
    result = []
    for start in starts:
        parts = []
        for lag in range(4):
            lo, hi = np.searchsorted(
                times, [start - 0.5 * lag, start + 0.5 - 0.5 * lag]
            )
            if lo + 1 >= hi or start - 1.5 < times[0]:
                raise ValueError("Incomplete causal history")
            parts.append(features(raw[lo:hi], bias))
        result.append(np.concatenate(parts))
    return np.stack(result), bias


def masked(x, training_mean, group):
    groups = {
        "mean": [0, 1, 2],
        "ac": [3, 4, 5, 6, 7, 8, 12],
        "correlation": [9, 10, 11],
    }
    if (
        group not in groups
        or x.ndim != 2
        or x.shape[1] != 52
        or training_mean.shape != (52,)
    ):
        raise ValueError("Known feature group and 52-dimensional context required")
    result = x.copy()
    indices = [lag * 13 + i for lag in range(4) for i in groups[group]]
    result[:, indices] = training_mean[indices]
    return result


def evaluate(parents, prediction):
    records = []
    for parent in parents:
        ids = np.asarray(parent["indices"])
        if len(ids) != round((parent["end_s"] - parent["start_s"]) * 2):
            raise ValueError("Full parent coverage required")
        value = float(np.maximum(prediction[ids], 0).sum() * 0.5)
        records.append(
            dict(
                run=parent["run"],
                role=parent["role"],
                reference_m=parent["reference_m"],
                predicted_m=value,
                error_m=value - parent["reference_m"],
            )
        )
    moving = [r for r in records if r["role"] == "moving"]
    stationary = [r for r in records if r["role"] == "stationary"]
    return dict(
        journeys=len(moving),
        mean_absolute_relative_error=float(
            np.mean([abs(r["error_m"]) / r["reference_m"] for r in moving])
        ),
        max_stationary_10s_false_distance_m=max(r["predicted_m"] for r in stationary),
        parents=records,
    )


def run(base, out):
    out.mkdir(parents=True, exist_ok=False)
    checkpoint = base / "model-comparison-context-r04/mlp-7-checkpoint.npz"
    reference_hashes = verify_references(base)
    save(
        out / "plan-before-analysis.json",
        dict(
            scope="Exploratory frozen Float32 diagnosis; no fitting or selection",
            primary_calibration=[2, 7],
            alternative_causal_rest_calibrations=[[8, 13], [10, 15]],
            feature_masks=["mean", "ac", "correlation"],
            mask_value="original training feature mean; no new scaler",
            history="newest-first four half-second windows",
            widths_s=0.5,
            moving_interval_s=[18, 35],
            stationary_intervals_s=[[20, 30], [30, 40], [40, 50]],
            membership="Original whole-session training/validation retained; latest batch remains development",
            time_sensitivity="17..36,16..37 and10..50 diagnostic accumulation only, unchanged reference; not alternate accepted scores",
            all_variants="Float32 only for diagnosis; deployed five references unchanged",
            raw_inputs_unchanged=True,
        ),
    )
    shutil.copy2(__file__, out / "diagnostic-source.py")
    dataset = base / "model-dataset-context-r04"
    rows = read(dataset / "windows.csv")
    stored = np.load(dataset / "features.npy")
    parent_metadata = load(dataset / "parents-and-split-before-features.json")
    with np.load(checkpoint) as z:
        mean, scale = z["feature_mean"], z["feature_scale"]
        weights = [z["p" + str(i)] for i in range(6)]
    sources = {}
    groups = {}
    replayed = 0
    for membership in ("training", "validation", "recent-development"):
        all_primary, all_alt8, all_alt10, parents, calibrations = [], [], [], [], []
        if membership != "recent-development":
            names = list(
                dict.fromkeys(r["run"] for r in rows if r["split"] == membership)
            )
        else:
            batch = base / "combined-diagnostic-batch-20261115-121854"
            names = [r["run"] for r in load(batch / "session.json")["runs"]]
            qualified = load(
                base / "combined-diagnostic-qualification-r02/model-evaluation.json"
            )
            accepted = {r["run"]: r["reference_m"] for r in qualified["moving"]}
        for name in names:
            if membership == "recent-development":
                capture = batch / name / "capture/nano"
                definitions = (
                    [
                        dict(
                            run=name,
                            role="moving",
                            start_s=18,
                            end_s=35,
                            reference_m=accepted[name],
                        )
                    ]
                    if name in accepted
                    else []
                )
                if name in ("pre-control", "post-control"):
                    definitions = [
                        dict(
                            run=name,
                            role="stationary",
                            start_s=a,
                            end_s=a + 10,
                            reference_m=0.0,
                        )
                        for a in (20, 30, 40)
                    ]
            else:
                capture = (
                    base / ("train-r02-auto-" + membership + "-r02") / name / "capture"
                )
                definitions = [
                    dict(
                        run=name,
                        role=(
                            "moving" if p["role"] == "moving_journey" else "stationary"
                        ),
                        start_s=p["start_s"],
                        end_s=p["end_s"],
                        reference_m=p["reference_distance_m"],
                    )
                    for p in parent_metadata
                    if p["split"] == membership
                    and p["run"] == name
                    and p["formal_evaluation"]
                ]
            manifest = load(capture / "capture.json")
            assert not manifest["issues"] and not manifest["near_full_scale_rows"]
            digest = hashlib.sha256(
                (capture / "acceleration.csv").read_bytes()
            ).hexdigest()
            if digest != manifest["checksums"]["acceleration.csv"]:
                raise ValueError("Changed raw input")
            sources[str(capture / "acceleration.csv")] = digest
            acc = read(capture / "acceleration.csv")
            times = np.array([float(r["t_device_us"]) / 1e6 for r in acc])
            raw = np.array(
                [[int(r["a" + axis + "_raw"]) for axis in "xyz"] for r in acc],
                np.float32,
            )
            starts = np.array(
                sorted(
                    {
                        a
                        for p in definitions
                        for a in np.arange(p["start_s"], p["end_s"], 0.5)
                    }
                )
            )
            if not len(starts):
                # Excluded original validation journey is still replay-checked below.
                starts = np.array(
                    sorted(
                        {
                            float(r["sensor_start_s"])
                            for r in rows
                            if r["split"] == membership and r["run"] == name
                        }
                    )
                )
            primary, bias = matrix(times, raw, starts)
            alternate8, bias8 = matrix(times, raw, starts, (8, 13))
            alternate10, bias10 = matrix(times, raw, starts, (10, 15))
            calibrations.append(
                dict(
                    run=name,
                    primary_bias_xyz=bias.tolist(),
                    bias8_xyz=bias8.tolist(),
                    bias10_xyz=bias10.tolist(),
                )
            )
            if membership != "recent-development":
                for i, row in enumerate(rows):
                    if row["split"] == membership and row["run"] == name:
                        j = int(
                            np.flatnonzero(starts == float(row["sensor_start_s"]))[0]
                        )
                        np.testing.assert_array_equal(primary[j], stored[i])
                        replayed += 1
            else:
                saved = np.load(capture.parent / "host-expectations.npz")
                indices = [
                    int(np.flatnonzero(saved["start_us"] == round(a * 1e6))[0])
                    for a in starts
                ]
                recomputed = mlp_predict(weights, transform(primary, mean, scale))
                np.testing.assert_allclose(
                    recomputed,
                    saved["predictions"][indices, 0],
                    atol=0.0001,
                    rtol=0.0001,
                )
            offset = len(all_primary)
            for definition in definitions:
                ids = (
                    np.flatnonzero(
                        (starts >= definition["start_s"])
                        & (starts < definition["end_s"])
                    )
                    + offset
                )
                parents.append(dict(**definition, indices=ids.tolist()))
            all_primary.extend(primary)
            all_alt8.extend(alternate8)
            all_alt10.extend(alternate10)
        x = np.array(all_primary)
        variants = {
            "frozen-primary": x,
            "calibration-8-13": np.array(all_alt8),
            "calibration-10-15": np.array(all_alt10),
        }
        variants.update(
            {
                "mask-" + group: masked(x, mean, group)
                for group in ("mean", "ac", "correlation")
            }
        )
        groups[membership] = dict(
            calibrations=calibrations,
            results={
                name: evaluate(
                    parents, mlp_predict(weights, transform(value, mean, scale))
                )
                for name, value in variants.items()
            },
        )
    assert replayed == len(rows)
    if verify_references(base) != reference_hashes:
        raise ValueError("Frozen model references changed")
    # Time-domain truncation check uses already-emitted outputs, never new alignment.
    timing = []
    for item in qualified["moving"]:
        saved = np.load(batch / item["run"] / "capture/host-expectations.npz")
        values = {}
        for lo, hi in [(18, 35), (17, 36), (16, 37), (10, 50)]:
            keep = (saved["start_us"] >= lo * 1000000) & (
                saved["start_us"] < hi * 1000000
            )
            values[f"{lo}-{hi}"] = float(
                np.maximum(saved["predictions"][keep, 0], 0).sum() * 0.5
            )
        timing.append(
            dict(
                run=item["run"],
                reference_m=item["reference_m"],
                float32_distances_m=values,
            )
        )
    save(
        out / "diagnosis.json",
        dict(
            original_feature_rows_replayed_exact=replayed,
            groups=groups,
            time_sensitivity=timing,
            source_sha256=sources,
            frozen_reference_hashes=reference_hashes,
            models_changed=False,
            no_device_commands_sent=True,
        ),
    )
    for membership, group in groups.items():
        print(
            membership,
            {
                name: round(r["mean_absolute_relative_error"] * 100, 3)
                for name, r in group["results"].items()
            },
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.base.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
