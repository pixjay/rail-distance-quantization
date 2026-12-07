"""Read-only r06 membership replay for a separate r07 quantization study."""

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from diagnose_cross_session import evaluate, matrix
from phase02_models import mlp_predict, transform

EXCLUDED = [
    "combined-diagnostic-batch-20261116-134207",
    "combined-diagnostic-batch-20261116-154045",
]


def load(path):
    return json.loads(path.read_text())


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_hashes(files):
    for name, expected in files.items():
        if digest(Path(name)) != expected:
            raise ValueError("Frozen input changed: " + name)


def validate_membership(training, validation):
    if set(training) & set(validation) or set(EXCLUDED) & set(training + validation):
        raise ValueError("Disjoint original development membership required")


def raw_features(capture, starts):
    manifest = load(capture / "capture.json")
    path = capture / "acceleration.csv"
    if (
        manifest["issues"]
        or manifest["near_full_scale_rows"]
        or digest(path) != manifest["checksums"]["acceleration.csv"]
    ):
        raise ValueError("Unchanged qualified raw capture required")
    rows = read(path)
    ticks = np.array([int(r["timestamp_raw_ticks"]) for r in rows])
    if not np.all(np.diff(ticks) == 384):
        raise ValueError("Consecutive original sensor ticks required")
    times = np.array([float(r["t_device_us"]) / 1e6 for r in rows])
    xyz = np.array(
        [[int(r["a" + a + "_raw"]) for a in "xyz"] for r in rows], np.float32
    )
    return matrix(times, xyz, np.asarray(starts))[0]


def condition(run):
    if run.startswith("stationary-pre") or run == "pre-control":
        return "stationary-pre"
    if run.startswith("stationary-post") or run == "post-control":
        return "stationary-post"
    for step in (1, 2, 3):
        if run.startswith(f"step0{step}") or run.startswith(f"step-{step}-"):
            return f"step0{step}"
    raise ValueError("Unknown training replay condition: " + run)


def replay_indices(members):
    result = []
    for name in ("stationary-pre", "stationary-post", "step01", "step02", "step03"):
        indices = [i for i, row in enumerate(members) if row["condition"] == name]
        if len(indices) < 24:
            raise ValueError("At least24 training rows per replay group required")
        result.extend(
            indices[int(i)] for i in np.linspace(0, len(indices) - 1, 24).astype(int)
        )
    if len(set(result)) != 120:
        raise ValueError("120 distinct training replay rows required")
    return result


def prepare(base, out):
    r06 = base / "multisession-development-r06"
    plan = load(r06 / "plan-before-fitting.json")
    meta = load(r06 / "dataset-before-fitting.json")
    validate_membership(plan["training_sessions"], plan["validation_sessions"])
    sources = dict(meta["sources"])
    dataset = base / "model-dataset-context-r04"
    for name, expected in load(dataset / "checksums-r04.json").items():
        sources[str(dataset / name)] = expected
    for name in (
        "training-data.npz",
        "dataset-before-fitting.json",
        "plan-before-fitting.json",
        "seed-23-checkpoint.npz",
        "seed-23-result.json",
    ):
        sources[str(r06 / name)] = digest(r06 / name)
    verify_hashes(sources)
    with np.load(r06 / "training-data.npz") as stored:
        tx = stored["features"].copy()
        ty = stored["target_speed_m_s"].copy()
    rows = read(dataset / "windows.csv")
    oldx = np.load(dataset / "features.npy")
    mask = np.array(
        [r["split"] == "training" and r["supervision_eligible"] == "True" for r in rows]
    )
    np.testing.assert_array_equal(tx[:381], oldx[mask])
    np.testing.assert_array_equal(
        ty[:381],
        np.array(
            [
                float(r["conditional_reference_speed_m_s"])
                for r, k in zip(rows, mask)
                if k
            ],
            np.float32,
        ),
    )
    members = [
        dict(
            training_index=i,
            session=plan["training_sessions"][0],
            run=r["run"],
            condition=condition(r["run"]),
            original_window_row=j,
        )
        for i, (j, r) in enumerate(
            (j, r) for j, (r, k) in enumerate(zip(rows, mask)) if k
        )
    ]
    cursor = 381
    for session in plan["training_sessions"][1:]:
        before = cursor
        for item in load(base / session / "session.json")["runs"]:
            run = item["run"]
            control = run in ("pre-control", "post-control")
            starts = np.arange(20, 50, 0.5) if control else np.arange(18, 35, 0.5)
            features = raw_features(base / session / run / "capture/nano", starts)
            np.testing.assert_array_equal(tx[cursor : cursor + len(starts)], features)
            for start in starts:
                members.append(
                    dict(
                        training_index=cursor,
                        session=session,
                        run=run,
                        condition=condition(run),
                        start_us=int(start * 1e6),
                    )
                )
                cursor += 1
        if cursor - before != meta["training_counts"][session]:
            raise ValueError("Training session count changed")
    if tx.shape != (1659, 52) or ty.shape != (1659,) or cursor != 1659:
        raise ValueError("Original1659 training rows required")
    groups = {}
    original = np.flatnonzero([r["split"] == "validation" for r in rows])
    groups["original-validation"] = oldx[original]
    parents = meta["validation"]["short-batch-validation"]["parents"]
    short = np.empty(
        (meta["validation"]["short-batch-validation"]["rows"], 52), np.float32
    )
    assigned = set()
    for run in dict.fromkeys(p["run"] for p in parents):
        current = [p for p in parents if p["run"] == run]
        starts = np.array(
            sorted(
                {s for p in current for s in np.arange(p["start_s"], p["end_s"], 0.5)}
            )
        )
        features = raw_features(
            base / plan["validation_sessions"][1] / run / "capture/nano", starts
        )
        for parent in current:
            selected = features[
                (starts >= parent["start_s"]) & (starts < parent["end_s"])
            ]
            short[parent["indices"]] = selected
            assigned.update(parent["indices"])
    if assigned != set(range(len(short))):
        raise ValueError("Incomplete validation coverage")
    groups["short-batch-validation"] = short
    with np.load(r06 / "seed-23-checkpoint.npz") as z:
        p = [z["p" + str(i)] for i in range(6)]
        mean, scale = z["feature_mean"], z["feature_scale"]
    oldmetrics = load(r06 / "seed-23-result.json")["metrics"]
    for name, features in groups.items():
        if len(features) != meta["validation"][name]["rows"]:
            raise ValueError("Validation count changed")
        measured = evaluate(
            meta["validation"][name]["parents"],
            mlp_predict(p, transform(features, mean, scale)),
        )
        if measured != oldmetrics[name]:
            raise ValueError("Original r06 validation replay changed: " + name)
    verify_hashes(sources)
    out.mkdir(parents=True, exist_ok=False)
    np.savez(out / "training.npz", features=tx, target_speed_m_s=ty)
    for name, features in groups.items():
        np.save(out / (name + ".npy"), features)
    save(out / "training-membership.json", members)
    save(
        out / "replay-membership.json",
        dict(
            indices=replay_indices(members),
            training_only=True,
            selection="24 evenly spaced indices in each of5 fixed groups",
        ),
    )
    save(
        out / "data-manifest.json",
        dict(
            training_sessions=plan["training_sessions"],
            validation_sessions=plan["validation_sessions"],
            excluded_assessment_sessions=EXCLUDED,
            training_counts=meta["training_counts"],
            training_rows=1659,
            calibration_rows=1659,
            validation=meta["validation"],
            original_r06_metrics_reproduced=True,
            original_excluded_validation_journey_preserved=True,
            sources=sources,
            final_test=False,
        ),
    )
    shutil.copy2(__file__, out / "data-preparation-source.py")
    save(
        out / "checksums.json",
        {p.name: digest(p) for p in out.iterdir() if p.name != "checksums.json"},
    )
    print(
        "Prepared unchanged1659 training rows,426+210 validation rows and120 training replay rows."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.base.resolve(), args.output.resolve())
