"""Fit one provisional image-to-plane homography, with separate check targets."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def hull(points):
    """Counterclockwise convex hull, excluding collinear interior points."""
    points = sorted(set(map(tuple, points)))

    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    halves = []
    for sequence in (points, list(reversed(points))):
        half = []
        for point in sequence:
            while len(half) >= 2 and cross(half[-2], half[-1], point) <= 0:
                half.pop()
            half.append(point)
        halves.append(half[:-1])
    return np.array(halves[0] + halves[1], dtype=float)


def normalize(points):
    center = points.mean(axis=0)
    radius = np.linalg.norm(points - center, axis=1).mean()
    if radius <= 1e-12:
        raise ValueError("Coincident reference points")
    scale = np.sqrt(2) / radius
    transform = np.array(
        [[scale, 0, -scale * center[0]], [0, scale, -scale * center[1]], [0, 0, 1.0]]
    )
    return (points - center) * scale, transform


def in_domain(points, valid_hull):
    inside = np.ones(len(points), dtype=bool)
    for a, b in zip(valid_hull, np.roll(valid_hull, -1, axis=0)):
        edge, offsets = b - a, points - a
        inside &= edge[0] * offsets[:, 1] - edge[1] * offsets[:, 0] >= -1e-7
    return inside


def project(matrix, points, valid_hull):
    """No predictions outside the fitted image polygon, including its boundary."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Finite Nx2 image coordinates required")
    if not np.all(in_domain(points, valid_hull)):
        raise ValueError("Extrapolation outside fit-target convex hull is forbidden")
    mapped = np.column_stack([points, np.ones(len(points))]) @ matrix.T
    if np.any(np.abs(mapped[:, 2]) < 1e-12):
        raise ValueError("Mapping contains a pole")
    return mapped[:, :2] / mapped[:, 2:]


def fit_plane(rows):
    ids = [row["observation_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Unique observation IDs required")
    if any(row["role"] not in ("fit", "check") for row in rows):
        raise ValueError("Every target needs an explicit fit/check role")
    if (
        len(
            {
                (row["source_video"], row["source_sha256"], row["source_frame_pts"])
                for row in rows
            }
        )
        != 1
    ):
        raise ValueError("Targets must belong to one identified source frame")
    if not rows or len(rows[0]["source_sha256"]) != 64:
        raise ValueError("Source SHA256 required")
    image = np.array(
        [
            [
                float(row["candidate_crossing_x_px"]),
                float(row["candidate_crossing_y_px"]),
            ]
            for row in rows
        ]
    )
    plane = np.array(
        [
            [float(row["physical_along_track_m"]), float(row["physical_lateral_m"])]
            for row in rows
        ]
    )
    if not np.isfinite(image).all() or not np.isfinite(plane).all():
        raise ValueError("Finite physical and image coordinates required")
    fit = np.array([row["role"] == "fit" for row in rows])
    if fit.sum() < 4 or (~fit).sum() < 2:
        raise ValueError("At least four fit and two held-out targets required")
    polygon = hull(image[fit])
    if len(polygon) < 3 or len(hull(plane[fit])) < 3:
        raise ValueError("Collinear reference geometry")
    source, source_transform = normalize(image[fit])
    destination, destination_transform = normalize(plane[fit])
    design = []
    for (u, v), (x, y) in zip(source, destination):
        design.extend(
            [
                [-u, -v, -1, 0, 0, 0, x * u, x * v, x],
                [0, 0, 0, -u, -v, -1, y * u, y * v, y],
            ]
        )
    _, singular, vt = np.linalg.svd(design, full_matrices=True)
    if np.count_nonzero(singular > singular[0] * 1e-12) < 8:
        raise ValueError("Degenerate homography constraints")
    matrix = (
        np.linalg.inv(destination_transform) @ vt[-1].reshape(3, 3) @ source_transform
    )
    matrix /= np.linalg.norm(matrix)
    denominators = np.column_stack([polygon, np.ones(len(polygon))]) @ matrix[2]
    if np.all(denominators < 0):
        matrix = -matrix
        denominators = -denominators
    # An affine denominator attains extrema at hull vertices; this checks the interior too.
    if np.min(denominators) <= 1e-12 or abs(np.linalg.det(matrix)) < 1e-15:
        raise ValueError(
            "Homography is singular or crosses a pole in the fitted domain"
        )
    mapped = in_domain(image, polygon)
    if np.count_nonzero(mapped & ~fit) < 2:
        raise ValueError("At least two held-out targets must lie inside the fit domain")
    predicted = np.full_like(plane, np.nan)
    predicted[mapped] = project(matrix, image[mapped], polygon)
    residuals = predicted - plane

    def statistics(mask):
        values = residuals[mask & mapped]
        return {
            "input_count": int(mask.sum()),
            "count": int((mask & mapped).sum()),
            "outside_domain_count": int((mask & ~mapped).sum()),
            "rms_along_track_m": float(np.sqrt(np.mean(values[:, 0] ** 2))),
            "max_abs_along_track_m": float(np.max(np.abs(values[:, 0]))),
            "rms_lateral_m": float(np.sqrt(np.mean(values[:, 1] ** 2))),
            "max_abs_lateral_m": float(np.max(np.abs(values[:, 1]))),
            "rms_planar_m": float(np.sqrt(np.mean(np.sum(values**2, axis=1)))),
            "max_planar_m": float(np.max(np.linalg.norm(values, axis=1))),
        }

    return {
        "status": "provisional_planar_homography_preview_only",
        "calibration_accepted": False,
        "model": "normalized_DLT_image_to_plane",
        "image_to_plane_matrix": matrix.tolist(),
        "valid_image_convex_hull_px": polygon.tolist(),
        "extrapolation_allowed": False,
        "fit_ids": [ids[i] for i in range(len(rows)) if fit[i]],
        "check_ids": [ids[i] for i in range(len(rows)) if not fit[i]],
        "outside_domain_check_ids": [
            ids[i] for i in range(len(rows)) if not fit[i] and not mapped[i]
        ],
        "fit_statistics": statistics(fit),
        "check_statistics": statistics(~fit),
        "observations": [
            dict(
                row,
                map_domain_status=(
                    "inside_fit_hull" if mapped[i] else "outside_fit_hull_no_prediction"
                ),
                predicted_along_track_m=float(predicted[i, 0]) if mapped[i] else None,
                predicted_lateral_m=float(predicted[i, 1]) if mapped[i] else None,
                residual_along_track_m=float(residuals[i, 0]) if mapped[i] else None,
                residual_lateral_m=float(residuals[i, 1]) if mapped[i] else None,
            )
            for i, row in enumerate(rows)
        ],
        "limitations": [
            "Check targets do not enter fitting or normalization; endpoints are not forced exact.",
            "Out-of-domain checks remain listed with null predictions/residuals; statistics state evaluated and omitted counts.",
            "One planar homography does not estimate or correct lens distortion.",
            "Coordinates inherit shared pitch, registration and row-geometry assumptions.",
            "Tape division is not total measurement uncertainty; pixel uncertainty remains unmeasured.",
            "Copied target heights and actual train-feature transfer require physical checks.",
            "No trajectory, accepted labels, timing or full uncertainty budget is supplied.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        with args.targets.open(newline="") as stream:
            report = fit_plane(list(csv.DictReader(stream)))
    except (ValueError, KeyError, np.linalg.LinAlgError) as error:
        parser.error(str(error))
    report["targets_source"] = str(args.targets)
    report["targets_sha256"] = hashlib.sha256(args.targets.read_bytes()).hexdigest()
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "plane-map.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    observations = report["observations"]
    with (args.out / "residuals.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(observations[0]))
        writer.writeheader()
        writer.writerows(observations)
    print(
        json.dumps(
            {
                key: report[key]
                for key in ("status", "fit_statistics", "check_statistics")
            }
        )
    )


if __name__ == "__main__":
    main()
