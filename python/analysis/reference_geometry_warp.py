"""Guarded candidate image registration; physical calibration remains separate."""

import numpy as np
from calibrate_plane import hull, in_domain

METHOD = "marker_reference_quadratic_v0.1"


def design(points):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Finite Nx2 image coordinates required")
    u, v = (points[:, 0] - 960) / 960, (points[:, 1] - 490) / 100
    return np.column_stack([np.ones(len(points)), u, v, u * u])


def supported(row):
    return bool(
        np.isfinite(row["signed_ncc"])
        and row["signed_ncc"] >= 0.90
        and not row["border_peak"]
    )


def fit_warp(rows, fit_ids, check_ids):
    ids = [r["target"] for r in rows]
    if (
        len(ids) != len(set(ids))
        or set(ids) != set(fit_ids) | set(check_ids)
        or len(fit_ids) != 12
        or len(check_ids) != 6
        or set(fit_ids) & set(check_ids)
    ):
        raise ValueError("Fixed unique twelve-fit/six-check marker split required")
    fit = [r for r in rows if r["target"] in fit_ids]
    if not all(supported(r) for r in fit):
        raise ValueError("Every fixed fit marker requires supported native imagery")
    current = np.array(
        [
            [r["reference_x_px"] + r["dx_px"], r["reference_y_px"] + r["dy_px"]]
            for r in fit
        ]
    )
    reference = np.array([[r["reference_x_px"], r["reference_y_px"]] for r in fit])
    coefficients, _, rank, _ = np.linalg.lstsq(
        design(current), reference - current, rcond=None
    )
    if rank != 4:
        raise ValueError("Degenerate fitting geometry")
    domain = np.asarray(hull(current))
    # For this basis the Jacobian determinant is linear in horizontal u.
    a, b, c = coefficients[1], coefficients[2], coefficients[3]
    u = (domain[:, 0] - 960) / 960
    determinant = (1 + (a[0] + 2 * c[0] * u) / 960) * (1 + b[1] / 100) - b[0] / 100 * (
        a[1] + 2 * c[1] * u
    ) / 960
    if not np.isfinite(determinant).all() or determinant.min() <= 0:
        raise ValueError("Warp folds or reverses its image domain")
    checks = []
    for row in rows:
        if row["target"] not in check_ids:
            continue
        point = np.array(
            [
                [
                    row["reference_x_px"] + row["dx_px"],
                    row["reference_y_px"] + row["dy_px"],
                ]
            ]
        )
        residual = (point + design(point) @ coefficients)[0] - [
            row["reference_x_px"],
            row["reference_y_px"],
        ]
        quality = supported(row)
        checks.append(
            dict(
                target=row["target"],
                input_supported=quality,
                residual_xy_px=residual.tolist(),
                passed=bool(quality and abs(residual).max() <= 2),
            )
        )
    represented = all(
        any(c["target"].startswith(pair + "-") and c["input_supported"] for c in checks)
        for pair in ("P03", "P05", "P07")
    )
    accepted = represented and all(c["passed"] for c in checks if c["input_supported"])
    return dict(
        method=METHOD,
        coefficients=coefficients.tolist(),
        current_fit_hull_px=domain.tolist(),
        minimum_jacobian=float(determinant.min()),
        checks=checks,
        each_check_pair_supported=represented,
        image_registration_supported=bool(accepted),
        original_raw_gate_reclassified=False,
        physical_reference_accepted=False,
        distance_labels_accepted=False,
    )


def transform(report, points):
    points = np.asarray(points, dtype=float)
    matrix = design(points)
    if not report["image_registration_supported"]:
        raise ValueError("Unsupported image registration")
    if not in_domain(points, np.array(report["current_fit_hull_px"])).all():
        raise ValueError("No current-image domain extrapolation")
    return points + matrix @ np.array(report["coefficients"])


class NativeMarkers:
    """Native RGB before crops. Vectorized NCC matches frozen 20px measurement."""

    def __init__(self, reference, markers):
        reference = np.asarray(reference)
        if reference.shape != (1080, 1920, 3) or not np.isfinite(reference).all():
            raise ValueError("Finite native 1920x1080 RGB reference required")
        self.markers = markers
        self.cache = []
        for marker in markers:
            x, y = int(marker["candidate_crossing_x_px"]), int(
                marker["candidate_crossing_y_px"]
            )
            if min(x, y) < 14 or x + 14 > 1920 or y + 14 > 1080:
                raise ValueError("Marker and search must fit image")
            patch = reference[y - 10 : y + 10, x - 10 : x + 10].mean(axis=2)
            patch -= patch.mean()
            energy = float((patch * patch).sum())
            if energy <= 0:
                raise ValueError("Reference marker lacks contrast")
            self.cache.append((x, y, patch.ravel(), energy))

    def measure(self, current):
        current = np.asarray(current)
        if current.shape != (1080, 1920, 3):
            raise ValueError("Native 1920x1080 RGB current image required")
        rows = []
        for marker, (x, y, template, energy) in zip(self.markers, self.cache):
            region = current[y - 14 : y + 14, x - 14 : x + 14].mean(axis=2)
            if not np.isfinite(region).all():
                raise ValueError("Nonfinite marker pixels")
            flat = np.lib.stride_tricks.sliding_window_view(region, (20, 20)).reshape(
                81, 400
            )
            flat = flat - flat.mean(axis=1, keepdims=True)
            denominator = np.sqrt(energy * (flat * flat).sum(axis=1))
            scores = np.divide(
                flat @ template,
                denominator,
                out=np.full(81, -np.inf),
                where=denominator > 0,
            )
            score, dx, dy = max(
                (float(scores[k]), k % 9 - 4, k // 9 - 4) for k in range(81)
            )
            rows.append(
                dict(
                    target=marker["observation_id"],
                    reference_x_px=x,
                    reference_y_px=y,
                    dx_px=dx,
                    dy_px=dy,
                    signed_ncc=score,
                    border_peak=abs(dx) == 4 or abs(dy) == 4,
                )
            )
        return rows
