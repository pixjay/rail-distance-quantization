"""Explicit reference-search revision; old ADR-012 search remains unchanged."""

import numpy as np
from reference_geometry_warp import NativeMarkers, fit_warp

METHOD = "stationary_anchor_search_v0.1"


def coarse_measure(detector, image):
    image = np.asarray(image)
    if image.shape != (1080, 1920, 3) or not np.isfinite(image).all():
        raise ValueError("Finite native anchor image required")
    radius = 12
    rows = []
    for marker, (x, y, template, energy) in zip(detector.markers, detector.cache):
        if min(x, y) < 22 or x + 22 > 1920 or y + 22 > 1080:
            raise ValueError("Full anchor search must fit native image")
        region = image[y - 22 : y + 22, x - 22 : x + 22].mean(axis=2)
        flat = np.lib.stride_tricks.sliding_window_view(region, (20, 20)).reshape(
            625, 400
        )
        flat = flat - flat.mean(axis=1, keepdims=True)
        denominator = np.sqrt(energy * (flat * flat).sum(axis=1))
        scores = np.divide(
            flat @ template,
            denominator,
            out=np.full(625, -np.inf),
            where=denominator > 0,
        )
        score, dx, dy = max(
            (float(scores[k]), k % 25 - radius, k // 25 - radius) for k in range(625)
        )
        rows.append(
            dict(
                target=marker["observation_id"],
                reference_x_px=x,
                reference_y_px=y,
                dx_px=dx,
                dy_px=dy,
                signed_ncc=score,
                border_peak=abs(dx) == radius or abs(dy) == radius,
            )
        )
    return rows


class AnchoredNativeMarkers:
    def __init__(self, reference, markers, anchor, fit_ids, check_ids):
        self.detector = NativeMarkers(reference, markers)
        self.anchor_rows = coarse_measure(self.detector, anchor)
        self.anchor_warp = fit_warp(self.anchor_rows, fit_ids, check_ids)
        if not self.anchor_warp["image_registration_supported"]:
            raise ValueError("Unsupported stationary anchor geometry")
        self.original_centres = [(x, y) for x, y, _, _ in self.detector.cache]
        self.offsets = [(r["dx_px"], r["dy_px"]) for r in self.anchor_rows]
        self.detector.cache = [
            (x + dx, y + dy, template, energy)
            for (x, y, template, energy), (dx, dy) in zip(
                self.detector.cache, self.offsets
            )
        ]
        for x, y, _, _ in self.detector.cache:
            if min(x, y) < 14 or x + 14 > 1920 or y + 14 > 1080:
                raise ValueError("Full fine search must fit native image")

    def measure(self, image):
        rows = self.detector.measure(image)
        for row, (x, y), (dx, dy) in zip(rows, self.original_centres, self.offsets):
            row["fine_dx_px"], row["fine_dy_px"] = row["dx_px"], row["dy_px"]
            row["reference_x_px"], row["reference_y_px"] = x, y
            row["dx_px"] += dx
            row["dy_px"] += dy
            row["border_peak"] = bool(
                row["border_peak"] or abs(row["dx_px"]) >= 12 or abs(row["dy_px"]) >= 12
            )
        return rows
