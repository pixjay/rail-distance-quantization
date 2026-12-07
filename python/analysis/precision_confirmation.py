"""r08 prospective physical confirmation: immutable inputs, quality before predictions."""

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from evaluate_r06_confirmation import metrics
from phase02_capture_expectations import expectations
from phase02_models import transform
from phase02_ptq import MATRIX as PTQ_MATRIX
from phase02_qat import MATRIX as QAT_MATRIX
from phase02_qat import forward


def load(path):
    return json.loads(path.read_text())


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def capture_rows(rows, start, end):
    """Padding is retained elsewhere; it cannot invalidate or supply observations."""
    if not np.isfinite([start, end]).all() or start >= end:
        raise ValueError("Finite ordered capture bounds required")
    selected = [r for r in rows if start <= float(r["source_pts_s"]) <= end]
    if (
        not selected
        or not np.isfinite([float(r["normalized_score"]) for r in selected]).all()
    ):
        raise ValueError("Finite actual-capture photometry required")
    pts = np.rint(np.array([float(r["source_pts_s"]) for r in selected]) * 60).astype(
        int
    )
    if np.any(np.diff(pts) != 1):
        raise ValueError("Consecutive actual-capture native frames required")
    return selected


def check_freeze(base, path):
    frozen = load(path)
    if frozen.get("purpose") != "r08-precision-confirmation":
        raise ValueError("Prospective r08 freeze required")
    root = base.resolve().parents[3]
    for name, expected in frozen["files"].items():
        source = (root / name).resolve()
        source.relative_to(root)
        if digest(source) != expected:
            raise ValueError("Frozen confirmation input changed: " + name)
    expected = {
        "Float32" if (w, a) == (32, 32) else f"PTQ-W{w}A{a}" for w, a in PTQ_MATRIX
    }
    expected.update(f"QAT-W{w}A{a}" for w, a in QAT_MATRIX)
    if len(frozen["models"]) != 23 or {m["id"] for m in frozen["models"]} != expected:
        raise ValueError("Complete14PTQ/9selected-QAT comparison required")
    for model in frozen["models"]:
        checkpoint = (root / model["checkpoint"]).resolve()
        checkpoint.relative_to(root)
        if str(checkpoint.relative_to(root)) not in frozen["files"]:
            raise ValueError("Every checkpoint requires a frozen hash")
    return frozen


def new_session(frozen, name):
    if (
        not name.startswith("r08-precision-confirmation-")
        or name in frozen["excluded_sessions"]
    ):
        raise ValueError("New preassigned r08 confirmation identity required")


def seal(base, session, freeze, out):
    frozen = check_freeze(base, freeze)
    new_session(frozen, session.name)
    plan = load(session / "plan.json")
    meta = load(session / "session.json")
    if (
        plan.get("purpose") != "r08-precision-confirmation"
        or not plan.get("reserved_accuracy_sealed")
        or plan.get("freeze_sha256") != digest(freeze)
        or not meta.get("acquisition_complete")
        or len(meta["runs"]) != 11
        or not all(r["passed"] for r in meta["runs"])
    ):
        raise ValueError("Complete preassigned sealed collection required")
    if datetime.fromisoformat(meta["started_utc"]) <= datetime.fromisoformat(
        frozen["created_utc"]
    ):
        raise ValueError("Confirmation collection must follow the prospective freeze")
    video = base.resolve().parents[3] / meta["reported_video"]
    record = dict(
        sealed_utc=datetime.now(timezone.utc).isoformat(),
        session=session.name,
        freeze_sha256=digest(freeze),
        video_path=str(video),
        video_sha256=digest(video),
        reserved_accuracy_sealed=True,
        no_model_accuracy_access=True,
        session_files_sha256={
            str(p.relative_to(session)): digest(p)
            for p in sorted(session.rglob("*"))
            if p.is_file()
        },
    )
    out.mkdir(parents=True, exist_ok=False)
    save(out / "identity-before-reference.json", record)
    return record


def verify_seal(session, record):
    if record["session"] != session.name or not record["reserved_accuracy_sealed"]:
        raise ValueError("Sealed session identity mismatch")
    for name, sha in record["session_files_sha256"].items():
        p = (session / name).resolve()
        p.relative_to(session.resolve())
        if digest(p) != sha:
            raise ValueError("Sealed raw evidence changed: " + name)
    if digest(Path(record["video_path"])) != record["video_sha256"]:
        raise ValueError("Sealed source video changed")


def reference_quality(reference, video):
    optical = load(video / "optical-review.json")
    refs = load(reference / "native-reference-review.json")
    if (
        not optical["all_primary_associate"]
        or not optical["all_sensitivities_associate"]
    ):
        raise ValueError(
            "Complete primary and sensitivity optical association required"
        )
    if len(optical["runs"]) != 11 or not all(
        r["full_visibility"] for r in optical["runs"]
    ):
        raise ValueError("Every actual capture must have complete visibility")
    if any(optical["decode"]["decode"].values()):
        raise ValueError("Source decode/corruption quality failed")
    native = read(reference / "native-reference.csv")
    qualified = {}
    failures = []
    for item in refs["runs"]:
        name = item["run"]
        if not item.get("conditional_reference_allocation_passed"):
            failures.append(
                dict(run=name, reason="Reference support/allocation failed")
            )
            continue
        clock = next(r for r in optical["runs"] if r["run"] == name)["results"][
            "0.75-0.35"
        ]
        valid = clock["valid_sensor_observation_interval_s"]
        if not valid[0] < 5 or not valid[1] > 55:
            failures.append(
                dict(run=name, reason="Optical domain does not cover5..55s")
            )
            continue
        rows = [r for r in native if r["run"] == name]
        if (
            not rows
            or any(r["supported"] != "True" for r in rows)
            or any(int(b["pts"]) - int(a["pts"]) != 1 for a, b in zip(rows, rows[1:]))
        ):
            failures.append(
                dict(run=name, reason="Unsupported/gapped native reference")
            )
            continue
        times = np.array([float(r["sensor_s"]) for r in rows])
        positions = np.array([float(r["mapped_x_m"]) for r in rows])
        if not np.isfinite(times).all() or not np.isfinite(positions).all():
            failures.append(dict(run=name, reason="Nonfinite native reference"))
            continue
        start = np.median(positions[(times >= 8) & (times <= 12)])
        end = np.median(positions[(times >= 48) & (times <= 52)])
        motion = times[(positions > start + 0.003) & (positions < end - 0.003)]
        if not len(motion) or motion.min() < 18 or motion.max() > 35:
            failures.append(dict(run=name, reason="Movement outside18..35s"))
            continue
        qualified[name] = dict(
            item, movement_band_sensor_s=[float(motion.min()), float(motion.max())]
        )
    tracked = read(video / "clip-01/tracked-feature-and-led.csv")
    times = np.array([float(r["video_pts_s"]) for r in tracked])
    controls = {}
    for name in ("pre-control", "post-control"):
        clock = next(r for r in optical["runs"] if r["run"] == name)["results"][
            "0.75-0.35"
        ]
        valid = clock["valid_sensor_observation_interval_s"]
        if not valid[0] < 20 or not valid[1] > 50:
            failures.append(
                dict(run=name, reason="Stationary optical domain incomplete")
            )
            continue
        sensor = (times - clock["offset_s"]) / clock["scale"]
        rows = [r for r, k in zip(tracked, (sensor >= 20) & (sensor <= 50)) if k]
        if (
            not rows
            or any(not r["F01_x_px"] or not r["F01_y_px"] for r in rows)
            or any(int(b["pts"]) - int(a["pts"]) != 1 for a, b in zip(rows, rows[1:]))
        ):
            failures.append(dict(run=name, reason="Stationary video incomplete"))
            continue
        ranges = [
            float(np.ptp([float(r["F01_" + axis + "_px"]) for r in rows]))
            for axis in ("x", "y")
        ]
        if not np.isfinite(ranges).all() or max(ranges) > 3:
            failures.append(
                dict(run=name, reason="Control exceeds3px stability screen")
            )
            continue
        controls[name] = dict(pixel_ranges_xy=ranges, supported=True)
    expected = {f"step-{step}-repeat-{rep}" for rep in (1, 2, 3) for step in (1, 2, 3)}
    return dict(
        qualified=qualified,
        controls=controls,
        failures=failures,
        complete_reference_matrix=(
            set(qualified) == expected and len(controls) == 2 and not failures
        ),
        reference_decisions_before_predictions=True,
        final_test=False,
    )


def score(base, session, freeze, seal_record, reference, video, out):
    frozen = check_freeze(base, freeze)
    new_session(frozen, session.name)
    verify_seal(session, seal_record)
    if seal_record["freeze_sha256"] != digest(freeze):
        raise ValueError("Sealed precollection freeze mismatch")
    quality = reference_quality(reference, video)
    out.mkdir(parents=True, exist_ok=False)
    save(out / "reference-decisions-before-predictions.json", quality)
    if not quality["complete_reference_matrix"]:
        save(
            out / "result.json",
            dict(
                status="incomplete_reference_quality",
                accuracy_evaluated=False,
                quality=quality,
            ),
        )
        return
    root = base.resolve().parents[3]
    arrays = []
    windows = []
    slices = {}
    for entry in load(session / "session.json")["runs"]:
        name = entry["run"]
        expected = expectations(base, session / name / "capture/nano")
        offset = len(windows)
        arrays.extend(expected["features"])
        windows.extend(
            dict(run=name, start_us=int(start)) for start in expected["start_us"]
        )
        slices[name] = slice(offset, len(windows))
    x = np.array(arrays, np.float32)
    results = []
    predictions = {}
    for spec in frozen["models"]:
        with np.load(root / spec["checkpoint"]) as z:
            p = [z["p" + str(i)] for i in range(6)]
            normalized = transform(x, z["feature_mean"], z["feature_scale"])
        speed = forward(
            p,
            normalized,
            spec["weight_bits"],
            spec["activation_bits"],
            spec["weight_scales"],
            spec["ranges"],
        )[0]
        if not np.isfinite(speed).all():
            raise ValueError("Nonfinite frozen-model output: " + spec["id"])
        moving = []
        stationary = []
        for name, part in slices.items():
            starts = np.array([r["start_us"] for r in windows[part]])
            values = speed[part]
            if name in quality["qualified"]:
                item = quality["qualified"][name]
                keep = (starts >= 18000000) & (starts < 35000000)
                if keep.sum() != 34:
                    raise ValueError("Incomplete moving windows")
                moving.append(
                    dict(
                        run=name,
                        reference_m=item["corrected_displacement_m"],
                        reference_scenario_m=item[
                            "total_conditional_reference_scenario_m"
                        ],
                        estimate_m=float(np.maximum(values[keep], 0).sum() * 0.5),
                        signed_integral_m=float(values[keep].sum() * 0.5),
                    )
                )
            else:
                for start in (20, 30, 40):
                    keep = (starts >= start * 1000000) & (
                        starts < (start + 10) * 1000000
                    )
                    if keep.sum() != 20:
                        raise ValueError("Incomplete stationary windows")
                    stationary.append(
                        dict(
                            run=name,
                            start_s=start,
                            estimate_m=float(np.maximum(values[keep], 0).sum() * 0.5),
                        )
                    )
        measured = metrics(moving, stationary, "estimate_m")
        constant = max(0, frozen["constant_training_speed_m_s"]) * 17
        constant_mae = float(
            np.mean([abs(constant - r["reference_m"]) for r in moving])
        )
        measured["moving_mae_below_training_constant"] = (
            measured["mean_absolute_error_m"] < constant_mae
        )
        measured["all_declared_targets_met"] = (
            measured["confirmation_gate_passed"]
            and measured["moving_mae_below_training_constant"]
        )
        results.append(
            dict(
                model=spec["id"], metrics=measured, moving=moving, stationary=stationary
            )
        )
        predictions[spec["id"]] = speed
    check_freeze(base, freeze)
    verify_seal(session, seal_record)
    np.savez(out / "all-window-predictions.npz", **predictions)
    save(out / "windows.json", windows)
    save(
        out / "result.json",
        dict(
            status="complete_physical_confirmation",
            models=results,
            models_evaluated=len(results),
            no_training_calibration_or_selection=True,
            current_device_models="r02",
            r07_execution_scope="Host replay on fresh physical raw data; recorded-feature C3 conversion separately verified for five references",
            original_source_unchanged=True,
            final_test=False,
            no_device_commands_sent=True,
        ),
    )
