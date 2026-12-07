"""One empirical along-track cubic after a provisional plane map; no accepted labels."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from calibrate_plane import fit_plane, in_domain, project


def fit_cubic(u, desired, interval):
    u, desired = np.asarray(u, dtype=float), np.asarray(desired, dtype=float)
    if (
        u.ndim != 1
        or desired.shape != u.shape
        or len(u) < 4
        or not np.isfinite(u).all()
        or not np.isfinite(desired).all()
    ):
        raise ValueError("At least four finite paired fitting coordinates required")
    lo, hi = map(float, interval)
    if not np.isfinite([lo, hi]).all() or lo >= hi:
        raise ValueError("Finite increasing validity interval required")
    design = np.column_stack([u**power for power in range(4)])
    coefficients, _, rank, _ = np.linalg.lstsq(design, desired, rcond=None)
    if rank < 4:
        raise ValueError("Degenerate cubic fitting coordinates")
    derivative = np.polynomial.polynomial.polyder(coefficients)
    probes = [lo, hi]
    if abs(derivative[2]) > 0:
        vertex = -derivative[1] / (2 * derivative[2])
        if lo < vertex < hi:
            probes.append(vertex)
    minimum = float(np.min(np.polynomial.polynomial.polyval(probes, derivative)))
    if minimum <= 0:
        raise ValueError("Cubic correction reverses or stalls within the valid domain")
    return coefficients, minimum


def apply_correction(report, points):
    base = report["baseline"]
    mapped = project(
        np.array(base["image_to_plane_matrix"]),
        points,
        np.array(base["valid_image_convex_hull_px"]),
    )
    correction = report["correction"]
    u = (mapped[:, 0] - correction["origin_m"]) / correction["scale_m"]
    mapped[:, 0] = correction["origin_m"] + correction[
        "scale_m"
    ] * np.polynomial.polynomial.polyval(u, correction["coefficients_ascending"])
    return mapped


def residual_statistics(rows):
    evaluated = [
        row for row in rows if row["corrected_residual_along_track_m"] is not None
    ]
    values = np.array([row["corrected_residual_along_track_m"] for row in evaluated])
    return {
        "input_count": len(rows),
        "evaluated_count": len(evaluated),
        "outside_domain_count": len(rows) - len(evaluated),
        "rms_along_track_m": (
            float(np.sqrt(np.mean(values**2))) if len(values) else None
        ),
        "max_abs_along_track_m": float(np.max(np.abs(values))) if len(values) else None,
    }


def fit_corrected_plane(rows):
    baseline = fit_plane(rows)
    fitting = [row for row in baseline["observations"] if row["role"] == "fit"]
    measured = np.array([float(row["physical_along_track_m"]) for row in fitting])
    origin, scale = float(measured.min()), float(np.ptp(measured))
    if scale <= 0 or len(np.unique(measured)) < 4:
        raise ValueError("Cubic needs four distinct along-track fitting coordinates")
    normalized_prediction = (
        np.array([row["predicted_along_track_m"] for row in fitting]) - origin
    ) / scale
    # A pole-free homography has coordinate extrema at vertices of its convex domain.
    vertex_coordinates = project(
        np.array(baseline["image_to_plane_matrix"]),
        np.array(baseline["valid_image_convex_hull_px"]),
        np.array(baseline["valid_image_convex_hull_px"]),
    )
    interval = [
        (float(vertex_coordinates[:, 0].min()) - origin) / scale,
        (float(vertex_coordinates[:, 0].max()) - origin) / scale,
    ]
    coefficients, minimum = fit_cubic(
        normalized_prediction, (measured - origin) / scale, interval
    )
    report = {
        "status": "provisional_plane_plus_along_track_cubic_development_candidate",
        "calibration_accepted": False,
        "blind_validation": False,
        "model": "normalized_DLT_then_one_monotone_along_track_cubic",
        "baseline": baseline,
        "correction": {
            "origin_m": origin,
            "scale_m": scale,
            "coefficients_ascending": coefficients.tolist(),
            "valid_normalized_baseline_x_interval": interval,
            "minimum_derivative": minimum,
            "formula": "u=(baseline_X-origin)/scale; corrected_X=origin+scale*(c0+c1*u+c2*u^2+c3*u^3); Y=baseline_Y",
        },
        "extrapolation_allowed": False,
        "limitations": [
            "Only original fit checker targets enter either stage and normalization.",
            "Existing checker/feature errors motivated the model; checks are development evidence, not fresh blind validation.",
            "This is an empirical along-track correction, not camera intrinsics or a measured lens model.",
            "The original image-domain hull and null out-of-domain records are retained; endpoints are not forced exact.",
            "Lateral coordinates are unchanged; shared physical references and unknown uncertainties remain.",
            "No physical accuracy bound, trajectory, timing calibration or accepted labels are supplied.",
        ],
    }
    observations = []
    for row in baseline["observations"]:
        predicted = None
        if row["predicted_along_track_m"] is not None:
            predicted = float(
                apply_correction(
                    report,
                    [
                        [
                            float(row["candidate_crossing_x_px"]),
                            float(row["candidate_crossing_y_px"]),
                        ]
                    ],
                )[0, 0]
            )
        observations.append(
            dict(
                row,
                corrected_along_track_m=predicted,
                corrected_residual_along_track_m=(
                    predicted - float(row["physical_along_track_m"])
                    if predicted is not None
                    else None
                ),
            )
        )
    report.update(
        observations=observations,
        fit_statistics=residual_statistics(
            [row for row in observations if row["role"] == "fit"]
        ),
        check_statistics=residual_statistics(
            [row for row in observations if row["role"] == "check"]
        ),
    )
    return report


def evaluate_features(report, rows):
    """Evaluate optional feature checks after the map is fixed; never refit."""
    source = report["baseline"]["observations"][0]
    ids = [row["observation_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Unique feature observation IDs required")
    observations = []
    for row in rows:
        if (row["source_video"], row["source_sha256"]) != (
            source["source_video"],
            source["source_sha256"],
        ):
            raise ValueError("Feature checks must match reference recording identity")
        if row["role"] not in (
            "feature_check_not_used_for_fitting",
            "repeat_check_not_used_for_fitting",
        ):
            raise ValueError("Feature data may only have explicit check/repeat roles")
        point = np.array(
            [
                [
                    float(row["candidate_feature_x_px"]),
                    float(row["candidate_feature_y_px"]),
                ]
            ]
        )
        physical = float(row["physical_position_m"])
        if not np.isfinite(point).all() or not np.isfinite(physical):
            raise ValueError("Finite feature pixels and physical positions required")
        base = report["baseline"]
        inside = bool(in_domain(point, np.array(base["valid_image_convex_hull_px"]))[0])
        baseline_x = corrected_x = None
        if inside:
            baseline_x = float(
                project(
                    np.array(base["image_to_plane_matrix"]),
                    point,
                    np.array(base["valid_image_convex_hull_px"]),
                )[0, 0]
            )
            corrected_x = float(apply_correction(report, point)[0, 0])
        observations.append(
            dict(
                row,
                map_domain_status=(
                    "inside_fit_hull" if inside else "outside_fit_hull_no_prediction"
                ),
                evaluated_baseline_along_track_m=baseline_x,
                evaluated_baseline_residual_along_track_m=(
                    baseline_x - physical if inside else None
                ),
                corrected_along_track_m=corrected_x,
                corrected_residual_along_track_m=(
                    corrected_x - physical if inside else None
                ),
            )
        )
    primary = [
        row
        for row in observations
        if row["role"] == "feature_check_not_used_for_fitting"
    ]
    return {
        "observations": observations,
        "first_pass_statistics": residual_statistics(primary),
        "all_observations_statistics": residual_statistics(observations),
        "calibration_accepted": False,
        "blind_validation": False,
    }


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", required=True, type=Path)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        report = fit_corrected_plane(read_csv(args.targets))
        report.update(
            targets_source=str(args.targets),
            targets_sha256=hashlib.sha256(args.targets.read_bytes()).hexdigest(),
        )
        if args.features:
            report["feature_checks"] = evaluate_features(
                report, read_csv(args.features)
            )
            report.update(
                features_source=str(args.features),
                features_sha256=hashlib.sha256(args.features.read_bytes()).hexdigest(),
            )
    except (ValueError, KeyError, np.linalg.LinAlgError) as error:
        parser.error(str(error))
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "plane-cubic-map.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    for name, rows in [
        ("marker-residuals.csv", report["observations"]),
        (
            "feature-residuals.csv",
            report.get("feature_checks", {}).get("observations", []),
        ),
    ]:
        if rows:
            with (args.out / name).open("w", newline="") as stream:
                writer = csv.DictWriter(
                    stream, fieldnames=list(rows[0]), lineterminator="\n"
                )
                writer.writeheader()
                writer.writerows(rows)
    print(
        json.dumps(
            {
                "fit": report["fit_statistics"],
                "check": report["check_statistics"],
                "feature": report.get("feature_checks", {}).get(
                    "first_pass_statistics"
                ),
            }
        )
    )


if __name__ == "__main__":
    main()
