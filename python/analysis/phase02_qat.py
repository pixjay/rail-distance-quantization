"""Frozen host QAT with explicit STE; no device access or range refitting."""

import argparse
import platform
import shutil
from pathlib import Path

import numpy as np
from phase02_models import normalized_weights, selection_key, transform
from phase02_ptq import activation
from phase02_train_r02 import load, read, save, score, sha, table

MATRIX = [(8, 8), (4, 8), (4, 4), (2, 8), (8, 2), (2, 2), (1, 8), (8, 1), (1, 1)]
SEEDS = [7, 23, 2026]


def quantized_weight(x, bits, scale):
    if bits == 32:
        return x.copy()
    if scale == 0:
        return np.zeros_like(x)
    if bits == 1:
        return (np.where(x >= 0, 1.0, -1.0) * scale).astype(np.float32)
    limit = 2 ** (bits - 1) - 1
    return (np.clip(np.rint(x / scale), -limit, limit) * scale).astype(np.float32)


def weight_mask(x, bits, scale):
    if bits == 32:
        return np.ones_like(x)
    endpoint = scale * (1 if bits == 1 else 2 ** (bits - 1) - 1)
    return (np.abs(x) <= endpoint).astype(np.float32)


def forward(p, x, wb, ab, scales, ranges):
    h = x
    cache = []
    for layer in range(2):
        w = quantized_weight(p[2 * layer], wb, scales[layer])
        pre = h @ w + p[2 * layer + 1]
        relu = np.maximum(pre, 0).astype(np.float32)
        quant = activation(relu, ab, ranges[layer])
        cache.append((h, w, pre, quant))
        h = quant
    return (h @ p[4] + p[5])[:, 0], cache


def loss_grad(p, x, y, duration, wb, ab, scales, ranges, l2=1e-5):
    prediction, cache = forward(p, x, wb, ab, scales, ranges)
    weights = normalized_weights(duration).astype(np.float32)
    residual = prediction - y
    loss = np.sum(weights * residual**2) + l2 * sum(
        np.sum(p[i] ** 2) for i in [0, 2, 4]
    )
    dy = (2 * weights * residual)[:, None]
    g = [None] * 6
    g[4] = cache[1][3].T @ dy + 2 * l2 * p[4]
    g[5] = dy.sum(axis=0)
    dh = dy @ p[4].T
    for layer in [1, 0]:
        h, w, pre, _ = cache[layer]
        mask = pre > 0
        if ab != 32:
            mask = mask & (pre <= ranges[layer])
        dz = dh * mask
        g[2 * layer] = (h.T @ dz) * weight_mask(
            p[2 * layer], wb, scales[layer]
        ) + 2 * l2 * p[2 * layer]
        g[2 * layer + 1] = dz.sum(axis=0)
        dh = dz @ w.T
    return float(loss), [v.astype(np.float32) for v in g]


def initialize(reference, seed):
    result = [v.copy() for v in reference]
    rng = np.random.default_rng(seed)
    for i in [0, 2]:
        rms = float(np.sqrt(np.mean(reference[i].astype(float) ** 2)))
        result[i] = (result[i] + rng.normal(0, 0.001 * rms, result[i].shape)).astype(
            np.float32
        )
    return result


def run(dataset, comparison, ptq, out):
    out.mkdir(exist_ok=False)
    inputs = {
        str(p): sha(p)
        for directory in [dataset, ptq]
        for p in directory.iterdir()
        if p.is_file()
    }
    checkpoint = comparison / "mlp-7-checkpoint.npz"
    inputs[str(checkpoint)] = sha(checkpoint)
    inputs[str(comparison / "comparison-summary.json")] = sha(
        comparison / "comparison-summary.json"
    )
    freeze = Path(
        "tests/results/quantization-distance-pilot-r00/phase-03/experiment-freeze-r02.md"
    )
    inputs[str(freeze)] = sha(freeze)
    save(out / "input-hashes-before-fitting.json", inputs)
    for name in [
        "phase02_qat.py",
        "phase02_ptq.py",
        "phase02_models.py",
        "phase02_train_r02.py",
    ]:
        shutil.copy2(Path(__file__).with_name(name), out / name)
    shutil.copy2(freeze, out / freeze.name)
    save(
        out / "budget-before-fitting.json",
        dict(
            matrix=MATRIX,
            seeds=SEEDS,
            max_updates=600,
            checkpoint_every=10,
            patience=150,
            learning_rate=0.0003,
            l2=0.00001,
            gradient_clip=5,
            python=platform.python_version(),
            numpy=np.__version__,
            calibration_frozen_from_ptq=True,
            validation_is_development=True,
            device_executed=False,
        ),
    )
    rows = read(dataset / "windows.csv")
    parents = load(dataset / "parents-and-split-before-features.json")
    x = np.load(dataset / "features.npy", allow_pickle=False)
    with np.load(checkpoint, allow_pickle=False) as stored:
        reference = [stored["p" + str(i)] for i in range(6)]
        mean = stored["feature_mean"]
        scale = stored["feature_scale"]
    z = transform(x, mean, scale)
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
        ],
        np.float32,
    )
    assert train.sum() == 381 and np.isfinite(y[train]).all() and np.isfinite(z).all()
    save(
        out / "training-membership.json",
        dict(
            row_indices=np.flatnonzero(train).tolist(),
            scaler_frozen=True,
            training_rows=int(train.sum()),
        ),
    )
    candidates = []
    for wb, ab in MATRIX:
        variant = f"W{wb}A{ab}"
        baseline = load(ptq / (variant + "-results.json"))
        scales = baseline["weight_scales"]
        ranges = baseline["ranges"]
        baseline_pred = np.array(
            [
                float(r["raw_predicted_speed_m_s"])
                for r in read(ptq / (variant + "-predictions.csv"))
            ],
            np.float32,
        )
        np.testing.assert_array_equal(
            forward(reference, z, wb, ab, scales, ranges)[0], baseline_pred
        )
        for seed in SEEDS:
            name = f"{variant}-seed{seed}"
            p = initialize(reference, seed)
            mom = [np.zeros_like(v) for v in p]
            variance = [np.zeros_like(v) for v in p]
            history = []
            best = None
            best_key = None
            best_epoch = 0
            for epoch in range(601):
                if epoch % 10 == 0:
                    pred = forward(p, z, wb, ab, scales, ranges)[0]
                    metrics, _ = score(rows, parents, pred, "validation")
                    key = selection_key(metrics)
                    loss, _ = loss_grad(
                        p, z[train], y[train], duration[train], wb, ab, scales, ranges
                    )
                    history.append(
                        dict(epoch=epoch, training_loss=loss, validation=metrics)
                    )
                    if best_key is None or key < best_key:
                        best_key = key
                        best_epoch = epoch
                        best = [v.copy() for v in p]
                    if epoch - best_epoch >= 150:
                        break
                if epoch == 600:
                    break
                _, gradient = loss_grad(
                    p, z[train], y[train], duration[train], wb, ab, scales, ranges
                )
                norm = np.sqrt(
                    sum(float(np.sum(g.astype(float) ** 2)) for g in gradient)
                )
                factor = min(1.0, 5 / max(norm, 1e-30))
                for i, g in enumerate(gradient):
                    g *= factor
                    mom[i] = 0.9 * mom[i] + 0.1 * g
                    variance[i] = 0.999 * variance[i] + 0.001 * g * g
                    p[i] -= (
                        0.0003
                        * (mom[i] / (1 - 0.9 ** (epoch + 1)))
                        / (np.sqrt(variance[i] / (1 - 0.999 ** (epoch + 1))) + 1e-8)
                    )
                    if not np.isfinite(p[i]).all():
                        raise ValueError("Nonfinite candidate; preserve partial run")
            pred = forward(best, z, wb, ab, scales, ranges)[0]
            record = dict(
                candidate=name,
                variant=variant,
                seed=seed,
                best_epoch=best_epoch,
                last_epoch=epoch,
                weight_scales=scales,
                ranges=ranges,
                evidence_level="host fake quantized",
                device_executed=False,
                packed_artifact=False,
            )
            for split in ["training", "validation"]:
                metrics, pp = score(rows, parents, pred, split)
                mask = np.array(
                    [
                        r["split"] == split and r["supervision_eligible"] == "True"
                        for r in rows
                    ]
                )
                error = np.maximum(pred[mask], 0) - y[mask]
                record[split] = dict(
                    metrics=metrics,
                    parents=pp,
                    qualified_speed_mae_m_s=float(np.abs(error).mean()),
                    qualified_speed_rmse_m_s=float(np.sqrt(np.mean(error**2))),
                    qualified_signed_speed_bias_m_s=float(error.mean()),
                )
            m = record["validation"]["metrics"]
            record["nominal_development_targets_met"] = (
                m["moving_mean_absolute_relative_error"] <= 0.1
                and m["stationary_max_false_distance_m"] <= 0.05
                and m["moving_mean_absolute_error_m"]
                < load(comparison / "comparison-summary.json")["selected"]["constant"][
                    "metrics"
                ]["moving_mean_absolute_error_m"]
            )
            save(out / (name + "-results.json"), record)
            save(out / (name + "-history.json"), history)
            np.savez(
                out / (name + "-checkpoint.npz"),
                **{"p" + str(i): v for i, v in enumerate(best)},
                feature_mean=mean,
                feature_scale=scale,
                weight_scales=np.array(scales),
                activation_ranges=np.array(ranges),
                weight_bits=wb,
                activation_bits=ab,
            )
            with np.load(
                out / (name + "-checkpoint.npz"), allow_pickle=False
            ) as stored:
                np.testing.assert_array_equal(
                    pred,
                    forward(
                        [stored["p" + str(i)] for i in range(6)],
                        transform(x, stored["feature_mean"], stored["feature_scale"]),
                        int(stored["weight_bits"]),
                        int(stored["activation_bits"]),
                        stored["weight_scales"].tolist(),
                        stored["activation_ranges"].tolist(),
                    )[0],
                )
            table(
                out / (name + "-predictions.csv"),
                [
                    dict(
                        **r,
                        raw_predicted_speed_m_s=float(pred[i]),
                        predicted_forward_distance_m=float(
                            max(0, pred[i]) * duration[i]
                        ),
                    )
                    for i, r in enumerate(rows)
                ],
            )
            candidates.append(record)
            print(
                name,
                epoch,
                best_epoch,
                m["moving_mean_absolute_relative_error"],
                m["stationary_max_false_distance_m"],
                flush=True,
            )
    selected = {
        f"W{w}A{a}": min(
            [r for r in candidates if r["variant"] == f"W{w}A{a}"],
            key=lambda r: selection_key(r["validation"]["metrics"]),
        )
        for w, a in MATRIX
    }
    assert all(sha(p) == h for p, h in inputs.items())
    save(
        out / "summary.json",
        dict(
            candidates=candidates,
            selected=selected,
            input_hashes_unchanged=True,
            ptq_initial_forward_replay_exact=True,
            checkpoint_replay_exact=True,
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


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("dataset", type=Path)
    a.add_argument("comparison", type=Path)
    a.add_argument("ptq", type=Path)
    a.add_argument("output", type=Path)
    v = a.parse_args()
    run(
        v.dataset.resolve(), v.comparison.resolve(), v.ptq.resolve(), v.output.resolve()
    )
