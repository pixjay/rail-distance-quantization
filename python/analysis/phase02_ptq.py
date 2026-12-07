"""Host fake-quantized PTQ; Float32 regression head and arithmetic."""

import argparse
import shutil
from pathlib import Path

import numpy as np
from phase02_models import mlp_predict, transform
from phase02_train_r02 import load, read, save, score, sha, table

MATRIX = (
    [(32, 32), (32, 8)]
    + [(b, 8) for b in [16, 8, 4, 2, 1]]
    + [(8, b) for b in [16, 4, 2, 1]]
    + [(b, b) for b in [4, 2, 1]]
)


def weight(x, bits):
    x = np.asarray(x, np.float32)
    if bits == 32:
        return x.copy(), None
    if bits == 1:
        scale = float(np.mean(np.abs(x)))
        return (np.where(x >= 0, 1.0, -1.0) * scale).astype(np.float32), scale
    qmax = 2 ** (bits - 1) - 1
    scale = float(np.max(np.abs(x))) / qmax
    if scale == 0:
        return np.zeros_like(x), 0.0
    return (np.clip(np.rint(x / scale), -qmax, qmax) * scale).astype(np.float32), scale


def activation(x, bits, maximum):
    if bits == 32:
        return x.copy()
    if maximum == 0:
        return np.zeros_like(x)
    scale = maximum / (2**bits - 1)
    return (np.rint(np.clip(x, 0, maximum) / scale) * scale).astype(np.float32)


def predict(p, x, wb, ab, ranges=None):
    h = x
    rs = []
    clips = []
    scales = []
    for layer in range(2):
        w, scale = weight(p[2 * layer], wb)
        scales.append(scale)
        h = np.maximum(h @ w + p[2 * layer + 1], 0).astype(np.float32)
        maximum = float(h.max()) if ranges is None else ranges[layer]
        rs.append(maximum)
        clips.append(
            dict(
                layer=layer,
                above_range=int(np.sum(h > maximum)),
                elements=h.size,
                rate=float(np.mean(h > maximum)),
            )
        )
        h = activation(h, ab, maximum)
    return (h @ p[4] + p[5]).reshape(-1), rs, clips, scales


def run(dataset, comparison, out):
    out.mkdir(exist_ok=False)
    checkpoint = comparison / "mlp-7-checkpoint.npz"
    paths = [
        dataset / "features.npy",
        dataset / "windows.csv",
        dataset / "parents-and-split-before-features.json",
        checkpoint,
        comparison / "comparison-summary.json",
    ]
    inputs = {str(p): sha(p) for p in paths}
    save(out / "inputs-before-computation.json", inputs)
    for name in ["phase02_ptq.py", "phase02_models.py", "phase02_train_r02.py"]:
        shutil.copy2(Path(__file__).with_name(name), out / name)
    plan = Path(
        "tests/results/quantization-distance-pilot-r00/phase-03/host-ptq-development-freeze-r01.md"
    )
    shutil.copy2(plan, out / plan.name)
    rows = read(dataset / "windows.csv")
    parents = load(dataset / "parents-and-split-before-features.json")
    x = np.load(dataset / "features.npy", allow_pickle=False)
    with np.load(checkpoint, allow_pickle=False) as stored:
        p = [stored["p" + str(i)] for i in range(6)]
        z = transform(x, stored["feature_mean"], stored["feature_scale"])
    train = np.array(
        [r["split"] == "training" and r["supervision_eligible"] == "True" for r in rows]
    )
    assert train.sum() == 381
    save(
        out / "calibration-membership.json",
        dict(
            row_indices=np.flatnonzero(train).tolist(),
            rows=381,
            selection="All training supervision-eligible rows; unchanged quality mask",
        ),
    )
    reference = mlp_predict(p, z)
    identity = predict(p, z, 32, 32)[0]
    np.testing.assert_array_equal(identity, reference)
    allresults = []
    for wb, ab in MATRIX:
        name = f"W{wb}A{ab}"
        _, ranges, _, scales = predict(p, z[train], wb, ab)
        pred, _, _, _ = predict(p, z, wb, ab, ranges)
        results = dict(
            variant=name,
            weight_bits=wb,
            activation_bits=ab,
            head="Float32",
            arithmetic="Float32 fake quantization",
            evidence_level="host simulated",
            ranges=ranges,
            weight_scales=scales,
            checkpoint_sha256=sha(checkpoint),
            packed_artifact=False,
            device_executed=False,
        )
        for split in ["training", "validation"]:
            mask = np.array([r["split"] == split for r in rows])
            qualified = (
                np.array([r["supervision_eligible"] == "True" for r in rows]) & mask
            )
            target = np.array(
                [
                    (
                        float(r["conditional_reference_speed_m_s"])
                        if r["conditional_reference_speed_m_s"]
                        else np.nan
                    )
                    for r in rows
                ]
            )
            error = np.maximum(pred[qualified], 0) - target[qualified]
            metrics, records = score(rows, parents, pred, split)
            results[split] = dict(
                metrics=metrics,
                parents=records,
                qualified_speed_mae_m_s=float(np.mean(np.abs(error))),
                qualified_speed_rmse_m_s=float(np.sqrt(np.mean(error**2))),
                qualified_signed_speed_bias_m_s=float(error.mean()),
                prediction_max_difference_from_float32_m_s=float(
                    np.max(np.abs(pred[mask] - reference[mask]))
                ),
                prediction_mean_absolute_difference_from_float32_m_s=float(
                    np.mean(np.abs(pred[mask] - reference[mask]))
                ),
                clipping=predict(p, z[mask], wb, ab, ranges)[2],
            )
        m = results["validation"]["metrics"]
        results["nominal_development_targets_met"] = (
            m["moving_mean_absolute_relative_error"] <= 0.1
            and m["stationary_max_false_distance_m"] <= 0.05
            and m["moving_mean_absolute_error_m"]
            < load(comparison / "comparison-summary.json")["selected"]["constant"][
                "metrics"
            ]["moving_mean_absolute_error_m"]
        )
        save(out / (name + "-results.json"), results)
        table(
            out / (name + "-predictions.csv"),
            [
                dict(
                    **r,
                    variant=name,
                    raw_predicted_speed_m_s=float(pred[i]),
                    predicted_forward_distance_m=float(max(0, pred[i]) * 0.5),
                    difference_from_float32_m_s=float(pred[i] - reference[i]),
                )
                for i, r in enumerate(rows)
            ],
        )
        allresults.append(results)
    assert all(sha(p) == h for p, h in inputs.items())
    save(
        out / "summary.json",
        dict(
            variants=allresults,
            input_hashes_unchanged=True,
            float32_replay_exact=True,
            calibration_training_only=True,
            final_test=False,
            no_device_commands=True,
        ),
    )
    save(
        out / "checksums.json",
        {
            p.name: sha(p)
            for p in out.iterdir()
            if p.is_file() and p.name != "checksums.json"
        },
    )
    for r in allresults:
        print(
            r["variant"],
            r["validation"]["metrics"]["moving_mean_absolute_relative_error"],
            r["validation"]["metrics"]["stationary_max_false_distance_m"],
            r["nominal_development_targets_met"],
        )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("dataset", type=Path)
    a.add_argument("comparison", type=Path)
    a.add_argument("output", type=Path)
    v = a.parse_args()
    run(v.dataset.resolve(), v.comparison.resolve(), v.output.resolve())
