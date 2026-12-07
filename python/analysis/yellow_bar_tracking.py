"""Prospective F01 tracker revision; no interpolation or future-frame search."""

import numpy as np


# Inherited color/shape/edge rule; predeclared crop origin y445 for shifted view.
def _local_extract(a, previous):
    left = max(0, int(previous) - 28)
    right = min(1920, int(previous) + 29)
    z = a[:, left:right].astype(float)
    r, g, b = z[:, :, 0], z[:, :, 1], z[:, :, 2]
    mask = (r > 120) & (g > 105) & (b < 0.65 * g) & (r > 0.9 * g) & (r < 1.45 * g)
    cols = np.flatnonzero(mask[23:71].sum(axis=0) > 28)
    groups = [
        x for x in np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1) if len(x)
    ]

    def plausible_bar(group):
        if len(group) < 8:
            return False
        yy = np.flatnonzero(mask[23:71, int(np.median(group))]) + 23
        return (
            max(
                (len(z) for z in np.split(yy, np.flatnonzero(np.diff(yy) > 1) + 1)),
                default=0,
            )
            >= 38
        )

    groups = [g for g in groups if plausible_bar(g)]
    if not groups:
        return None, None, previous
    group = min(groups, key=lambda x: abs(float(np.median(x)) + left - previous))
    xmid = int(np.median(group))
    previous = float(np.median(group)) + left
    ys = np.flatnonzero(mask[23:71, xmid]) + 23
    ys = max(np.split(ys, np.flatnonzero(np.diff(ys) > 1) + 1), key=len)
    y = float((ys[0] + ys[-1]) / 2)
    ymid = int(round(y))
    xs = np.flatnonzero(mask[max(0, ymid - 2) : ymid + 3].sum(axis=0) >= 3)
    xgroups = [x for x in np.split(xs, np.flatnonzero(np.diff(xs) > 1) + 1) if len(x)]
    xgroup = min(xgroups, key=lambda x: abs(float(np.median(x)) - xmid))
    x = float(xgroup[-1] + left + 0.5)
    return x, y + 445, previous


METHOD = "yellow_bar_unique_reacquisition_v0.1"


def _global_groups(a):
    z = a.astype(float)
    r, g, b = z[:, :, 0], z[:, :, 1], z[:, :, 2]
    mask = (r > 120) & (g > 105) & (b < 0.65 * g) & (r > 0.9 * g) & (r < 1.45 * g)
    cols = np.flatnonzero(mask[23:71].sum(axis=0) > 28)
    groups = [
        x for x in np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1) if len(x)
    ]
    result = []
    for group in groups:
        if len(group) < 8:
            continue
        yy = np.flatnonzero(mask[23:71, int(np.median(group))]) + 23
        if (
            max(
                (len(v) for v in np.split(yy, np.flatnonzero(np.diff(yy) > 1) + 1)),
                default=0,
            )
            >= 38
        ):
            result.append(group)
    return result


def extract_with_status(a, previous):
    a = np.asarray(a)
    if (
        a.shape != (96, 1920, 3)
        or not np.isfinite(a).all()
        or not np.isfinite(previous)
    ):
        raise ValueError("Finite native fixed F01 crop and previous position required")
    x, y, new_previous = _local_extract(a, previous)
    if x is not None:
        return x, y, new_previous, "local"
    groups = _global_groups(a)
    if len(groups) != 1:
        return None, None, previous, "ambiguous" if len(groups) > 1 else "unsupported"
    # A complete global candidate must fit the existing local search footprint.
    group = groups[0]
    if len(group) > 56:
        return None, None, previous, "unsupported"
    x, y, new_previous = _local_extract(a, float(np.median(group)))
    if x is None:
        return None, None, previous, "unsupported"
    return x, y, new_previous, "global_unique"


def extract(a, previous):
    return extract_with_status(a, previous)[:3]
