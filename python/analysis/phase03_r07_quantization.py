"""Frozen r07 multi-session PTQ/QAT study; host-only and no final-test access."""

import argparse
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from develop_multisession_r06 import selection_key
from diagnose_cross_session import evaluate
from phase02_models import mlp_predict, transform
from phase02_ptq import MATRIX as PTQ_MATRIX
from phase02_ptq import predict as ptq_predict
from phase02_qat import MATRIX as QAT_MATRIX
from phase02_qat import SEEDS, forward, initialize, loss_grad
from phase03_r07_data import digest, load, save, validate_membership, verify_hashes

QAT_BUDGET = dict(
    max_updates=600,
    checkpoint_every=10,
    patience=150,
    learning_rate=0.0003,
    l2=0.00001,
    gradient_clip=5,
)


def check_freeze(path):
    frozen = load(path)
    if frozen.get("purpose") != "r07-quantization-development":
        raise ValueError("A separate r07 precomputation freeze is required")
    root = Path(frozen["repository_root"]).resolve()
    paths = {}
    for name, sha in frozen["files"].items():
        p = (root / name).resolve()
        p.relative_to(root)
        paths[str(p)] = sha
    verify_hashes(paths)
    if (
        frozen["ptq_matrix"] != [list(p) for p in PTQ_MATRIX]
        or frozen["qat_matrix"] != [list(p) for p in QAT_MATRIX]
        or frozen["seeds"] != SEEDS
    ):
        raise ValueError("Frozen precision matrix/seed budget changed")
    if frozen["qat_budget"] != QAT_BUDGET:
        raise ValueError("Frozen optimizer budget changed")
    return frozen, root


def study(path):
    frozen, root = check_freeze(path)
    data = root / frozen["data_directory"]
    meta = load(data / "data-manifest.json")
    validate_membership(meta["training_sessions"], meta["validation_sessions"])
    with np.load(data / "training.npz") as z:
        x, y = z["features"], z["target_speed_m_s"]
    if (
        x.shape != (1659, 52)
        or y.shape != (1659,)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Finite1659-row original training membership required")
    with np.load(root / frozen["checkpoint"]) as z:
        p = [z["p" + str(i)] for i in range(6)]
        mean, scale = z["feature_mean"], z["feature_scale"]
    groups = {
        name: dict(x=np.load(data / (name + ".npy")), parents=v["parents"])
        for name, v in meta["validation"].items()
    }
    for g in groups.values():
        g["z"] = transform(g["x"], mean, scale)
    return frozen, root, data, p, mean, scale, transform(x, mean, scale), y, groups


def metrics(groups, predictions):
    result = {}
    for name, group in groups.items():
        m = evaluate(group["parents"], predictions[name])
        moving = [p for p in m["parents"] if p["role"] == "moving"]
        m["mean_absolute_error_m"] = float(np.mean([abs(p["error_m"]) for p in moving]))
        m["max_absolute_relative_error"] = max(
            abs(p["error_m"]) / p["reference_m"] for p in moving
        )
        result[name] = m
    return result


def targets(measured, constant):
    return all(
        m["mean_absolute_relative_error"] <= 0.1
        and m["max_stationary_10s_false_distance_m"] <= 0.05
        and m["mean_absolute_error_m"] < constant[name]["mean_absolute_error_m"]
        for name, m in measured.items()
    )


def begin(out, freeze, family):
    out.mkdir(parents=True, exist_ok=False)
    save(
        out / "identity-before-computation.json",
        dict(
            created_utc=datetime.now(timezone.utc).isoformat(),
            family=family,
            freeze_sha256=digest(freeze),
            no_device_commands=True,
            final_test=False,
        ),
    )
    for name in (
        "phase03_r07_quantization.py",
        "phase03_r07_data.py",
        "phase02_ptq.py",
        "phase02_qat.py",
        "phase02_models.py",
        "diagnose_cross_session.py",
        "develop_multisession_r06.py",
    ):
        shutil.copy2(Path(__file__).with_name(name), out / name)
    shutil.copy2(freeze, out / "precomputation-freeze.json")


def finish(out):
    save(
        out / "checksums.json",
        {
            p.name: digest(p)
            for p in out.iterdir()
            if p.is_file() and p.name != "checksums.json"
        },
    )


def run_ptq(freeze, out):
    frozen, root, data, p, mean, scale, tx, ty, groups = study(freeze)
    begin(out, freeze, "PTQ")
    constant = metrics(
        groups,
        {name: np.full(len(g["z"]), float(ty.mean())) for name, g in groups.items()},
    )
    save(
        out / "constant-training-mean-baseline.json",
        dict(speed_m_s=float(ty.mean()), metrics=constant),
    )
    reference = {name: mlp_predict(p, g["z"]) for name, g in groups.items()}
    np.testing.assert_array_equal(ptq_predict(p, tx, 32, 32)[0], mlp_predict(p, tx))
    calibration = load(data / "training-membership.json")
    save(
        out / "calibration-membership.json",
        dict(
            rows=len(tx),
            row_ids=calibration,
            selection="Every original r06 training row, no validation/assessment rows",
        ),
    )
    results = []
    for wb, ab in PTQ_MATRIX:
        name = f"W{wb}A{ab}"
        _, ranges, _, scales = ptq_predict(p, tx, wb, ab)
        pred = {
            key: ptq_predict(p, g["z"], wb, ab, ranges)[0] for key, g in groups.items()
        }
        training, _, training_clips, _ = ptq_predict(p, tx, wb, ab, ranges)
        measured = metrics(groups, pred)
        record = dict(
            variant=name,
            family="PTQ",
            checkpoint_sha256=digest(root / frozen["checkpoint"]),
            weight_bits=wb,
            activation_bits=ab,
            ranges=ranges,
            weight_scales=scales,
            metrics=measured,
            selection_key=list(selection_key(measured)),
            all_development_targets_met=targets(measured, constant),
            signed_training_speed_mse=float(np.mean((training - ty) ** 2)),
            calibration_rows=len(tx),
            training_clipping=training_clips,
            validation_clipping={
                k: ptq_predict(p, g["z"], wb, ab, ranges)[2] for k, g in groups.items()
            },
            prediction_difference_from_float32={
                k: dict(
                    max_m_s=float(np.max(np.abs(pred[k] - reference[k]))),
                    mean_absolute_m_s=float(np.mean(np.abs(pred[k] - reference[k]))),
                )
                for k in groups
            },
            arithmetic="Float32 fake quantization",
            head="Float32",
            packed_artifact=False,
            device_executed=False,
            final_test=False,
        )
        if (wb, ab) == (32, 32):
            for key in groups:
                np.testing.assert_array_equal(pred[key], reference[key])
        save(out / (name + "-results.json"), record)
        np.savez(out / (name + "-predictions.npz"), training=training, **pred)
        results.append(record)
        print(
            name,
            {
                k: round(v["mean_absolute_relative_error"] * 100, 3)
                for k, v in measured.items()
            },
            "pass" if record["all_development_targets_met"] else "fail",
            flush=True,
        )
    check_freeze(freeze)
    save(
        out / "summary.json",
        dict(
            variants=results,
            constant_baseline=constant,
            calibration_training_only=True,
            input_hashes_unchanged=True,
            float32_replay_exact=True,
            no_variant_selected_for_adoption=True,
            device_changed=False,
            final_test=False,
        ),
    )
    finish(out)


def run_qat(freeze, ptq, out):
    frozen, root, data, reference, mean, scale, tx, ty, groups = study(freeze)
    ptq_identity = load(ptq / "identity-before-computation.json")
    if ptq_identity["freeze_sha256"] != digest(freeze):
        raise ValueError("Matching frozen r07 PTQ calibration required")
    inputs = {str(ptq / name): h for name, h in load(ptq / "checksums.json").items()}
    verify_hashes(inputs)
    begin(out, freeze, "QAT")
    save(out / "ptq-hashes-before-fitting.json", inputs)
    constant = load(ptq / "constant-training-mean-baseline.json")["metrics"]
    duration = np.full(len(tx), 0.5)
    results = []
    for wb, ab in QAT_MATRIX:
        variant = f"W{wb}A{ab}"
        calibration = load(ptq / (variant + "-results.json"))
        scales, ranges = calibration["weight_scales"], calibration["ranges"]
        with np.load(ptq / (variant + "-predictions.npz")) as stored:
            for name, g in groups.items():
                np.testing.assert_array_equal(
                    forward(reference, g["z"], wb, ab, scales, ranges)[0], stored[name]
                )
            np.testing.assert_array_equal(
                forward(reference, tx, wb, ab, scales, ranges)[0], stored["training"]
            )
        for seed in SEEDS:
            name = f"{variant}-seed{seed}"
            p = initialize(reference, seed)
            momentum = [np.zeros_like(v) for v in p]
            variance = [np.zeros_like(v) for v in p]
            history = []
            best, best_key, best_epoch = None, None, 0
            for epoch in range(601):
                if epoch % 10 == 0:
                    prediction = {
                        key: forward(p, g["z"], wb, ab, scales, ranges)[0]
                        for key, g in groups.items()
                    }
                    measured = metrics(groups, prediction)
                    key = selection_key(measured)
                    loss, _ = loss_grad(p, tx, ty, duration, wb, ab, scales, ranges)
                    history.append(
                        dict(
                            epoch=epoch,
                            training_loss=loss,
                            metrics=measured,
                            key=list(key),
                        )
                    )
                    if best_key is None or key < best_key:
                        best, best_key, best_epoch = [v.copy() for v in p], key, epoch
                    if epoch - best_epoch >= 150:
                        break
                if epoch == 600:
                    break
                _, gradient = loss_grad(p, tx, ty, duration, wb, ab, scales, ranges)
                norm = np.sqrt(
                    sum(float(np.sum(g.astype(float) ** 2)) for g in gradient)
                )
                factor = min(1.0, 5 / max(norm, 1e-30))
                for i, g in enumerate(gradient):
                    g *= factor
                    momentum[i] = 0.9 * momentum[i] + 0.1 * g
                    variance[i] = 0.999 * variance[i] + 0.001 * g * g
                    p[i] -= (
                        0.0003
                        * (momentum[i] / (1 - 0.9 ** (epoch + 1)))
                        / (np.sqrt(variance[i] / (1 - 0.999 ** (epoch + 1))) + 1e-8)
                    )
                    if not np.isfinite(p[i]).all():
                        raise ValueError("Nonfinite candidate; retain partial evidence")
            prediction = {
                key: forward(best, g["z"], wb, ab, scales, ranges)[0]
                for key, g in groups.items()
            }
            measured = metrics(groups, prediction)
            file = out / (name + "-checkpoint.npz")
            np.savez(
                file,
                **{"p" + str(i): v for i, v in enumerate(best)},
                feature_mean=mean,
                feature_scale=scale,
                weight_scales=np.array(scales),
                activation_ranges=np.array(ranges),
                weight_bits=wb,
                activation_bits=ab,
            )
            with np.load(file) as z:
                for key, g in groups.items():
                    np.testing.assert_array_equal(
                        prediction[key],
                        forward(
                            [z["p" + str(i)] for i in range(6)],
                            transform(g["x"], z["feature_mean"], z["feature_scale"]),
                            wb,
                            ab,
                            z["weight_scales"].tolist(),
                            z["activation_ranges"].tolist(),
                        )[0],
                    )
            record = dict(
                candidate=name,
                variant=variant,
                family="QAT",
                seed=seed,
                best_epoch=best_epoch,
                last_epoch=epoch,
                metrics=measured,
                key=list(best_key),
                ranges=ranges,
                weight_scales=scales,
                weight_bits=wb,
                activation_bits=ab,
                checkpoint_sha256=digest(file),
                all_development_targets_met=targets(measured, constant),
                arithmetic="Float32 fake quantization",
                head="Float32",
                packed_artifact=False,
                device_executed=False,
                final_test=False,
            )
            save(out / (name + "-results.json"), record)
            save(out / (name + "-history.json"), history)
            np.savez(out / (name + "-predictions.npz"), **prediction)
            results.append(record)
            print(
                name,
                "epoch",
                best_epoch,
                {
                    k: round(v["mean_absolute_relative_error"] * 100, 3)
                    for k, v in measured.items()
                },
                "pass" if record["all_development_targets_met"] else "fail",
                flush=True,
            )
    selected = {
        f"W{w}A{a}": min(
            [r for r in results if r["variant"] == f"W{w}A{a}"],
            key=lambda r: tuple(r["key"]),
        )
        for w, a in QAT_MATRIX
    }
    check_freeze(freeze)
    verify_hashes(inputs)
    save(
        out / "summary.json",
        dict(
            candidates=results,
            selected=selected,
            input_hashes_unchanged=True,
            ptq_initial_forward_replay_exact=True,
            checkpoint_replay_exact=True,
            no_variant_selected_for_adoption=True,
            device_changed=False,
            final_test=False,
        ),
    )
    finish(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=["ptq", "qat"])
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ptq", type=Path)
    args = parser.parse_args()
    if args.family == "ptq":
        run_ptq(args.freeze.resolve(), args.out.resolve())
    else:
        if args.ptq is None:
            parser.error("--ptq required for QAT")
        run_qat(args.freeze.resolve(), args.ptq.resolve(), args.out.resolve())
