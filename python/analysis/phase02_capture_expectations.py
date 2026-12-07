"""Independent complete causal windows/predictions for a strict raw Nano capture."""

from pathlib import Path

import numpy as np
from phase02_models import features, mlp_predict, transform
from phase02_qat import forward
from phase02_train_r02 import load, read, sha

MODELS = ["Float32", "PTQ-W8A8", "QAT-W8A8", "PTQ-W4A4", "QAT-W4A4"]


def verify_references(base):
    base = base.resolve()
    ledger = load(base / "c3-wire-replay-r01/inputs-before-export.json")
    selected = {
        p: h
        for p, h in ledger.items()
        if any(
            "/" + folder + "/" in p
            for folder in (
                "model-comparison-context-r04",
                "host-qat-r01",
                "host-ptq-r01",
            )
        )
    }
    if len(selected) < 6:
        raise ValueError("Frozen reference ledger incomplete")
    for p, h in selected.items():
        if sha(Path(p)) != h:
            raise ValueError("Frozen numerical reference changed: " + Path(p).name)
    return selected


def expectations(base, capture):
    references = verify_references(base)
    info = load(capture / "capture.json")
    if info["issues"] or info["near_full_scale_rows"]:
        raise ValueError("Invalid raw capture")
    if sha(capture / "acceleration.csv") != info["checksums"]["acceleration.csv"]:
        raise ValueError("Raw capture checksum changed")
    rows = read(capture / "acceleration.csv")
    ticks = [int(r["timestamp_raw_ticks"]) for r in rows]
    for a, b in zip(ticks, ticks[1:]):
        if (b - a) % 2**32 != 384:
            raise ValueError("Non-contiguous sensor clock")
    denominator = int(info["timestamp_tick_denominator"])
    first = ticks[0]
    last = first + 384 * (len(ticks) - 1)
    width = 500000 * denominator
    calibration_end = first * 50000 + 7000000 * denominator
    start = ((calibration_end + width - 1) // width) * 500000 + 1500000
    starts = []
    while (start + 500000) * denominator <= last * 50000:
        starts.append(start)
        start += 500000
    if not starts:
        raise ValueError("No complete feature windows")
    times = np.array([float(r["t_device_us"]) / 1e6 for r in rows])
    raw = np.array(
        [[int(r["a" + axis + "_raw"]) for axis in "xyz"] for r in rows], np.float32
    )
    bias = raw[(times >= times[0] + 2) & (times < times[0] + 7)].mean(axis=0)
    xs = []
    for start in starts:
        parts = []
        for lag in range(4):
            lo, hi = np.searchsorted(
                times,
                [(start - lag * 500000) / 1e6, (start + 500000 - lag * 500000) / 1e6],
            )
            if lo + 1 >= hi:
                raise ValueError("Incomplete window")
            parts.append(features(raw[lo:hi], bias))
        xs.append(np.concatenate(parts))
    x = np.stack(xs)
    checkpoint = base / "model-comparison-context-r04/mlp-7-checkpoint.npz"
    qat = load(base / "host-qat-r01/summary.json")
    paths = [checkpoint, base / "host-qat-r01/summary.json"]
    predictions = []
    with np.load(checkpoint, allow_pickle=False) as z:
        mean = z["feature_mean"]
        scale = z["feature_scale"]
    normalized = transform(x, mean, scale)
    for family, bits in [
        ("Float32", None),
        ("PTQ", (8, 8)),
        ("QAT", (8, 8)),
        ("PTQ", (4, 4)),
        ("QAT", (4, 4)),
    ]:
        source = checkpoint
        metadata = None
        if family == "PTQ":
            source_metadata = (
                base / "host-ptq-r01" / f"W{bits[0]}A{bits[1]}-results.json"
            )
            metadata = load(source_metadata)
            paths.append(source_metadata)
        if family == "QAT":
            metadata = qat["selected"][f"W{bits[0]}A{bits[1]}"]
            source = base / "host-qat-r01" / (metadata["candidate"] + "-checkpoint.npz")
            paths.append(source)
        with np.load(source, allow_pickle=False) as z:
            np.testing.assert_array_equal(z["feature_mean"], mean)
            np.testing.assert_array_equal(z["feature_scale"], scale)
            weights = [z["p" + str(i)] for i in range(6)]
        predictions.append(
            mlp_predict(weights, normalized)
            if bits is None
            else forward(
                weights,
                normalized,
                bits[0],
                bits[1],
                metadata["weight_scales"],
                metadata["ranges"],
            )[0]
        )
    if verify_references(base) != references:
        raise ValueError("References changed during prediction")
    return dict(
        start_us=np.array(starts, np.int64),
        features=x,
        predictions=np.stack(predictions, axis=1),
        model_hashes={str(p): sha(p) for p in paths},
    )
