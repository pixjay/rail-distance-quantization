"""Small offline numerical models; no acquisition, actuation or device-cost claims."""

import numpy as np

FEATURE_NAMES = tuple(
    [f"mean_minus_prerest_{a}" for a in "xyz"]
    + [f"ac_std_{a}" for a in "xyz"]
    + [f"difference_rms_{a}" for a in "xyz"]
    + [f"lag_one_correlation_{a}" for a in "xyz"]
    + ["vector_ac_rms"]
)


def features(raw_xyz, prerest_mean):
    """Float32 acceleration-only features of a completed, nonempty window."""
    raw = np.asarray(raw_xyz, dtype=np.float32)
    bias = np.asarray(prerest_mean, dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != 3 or len(raw) < 2 or bias.shape != (3,):
        raise ValueError("At least two XYZ samples and one earlier XYZ mean required")
    if not np.isfinite(raw).all() or not np.isfinite(bias).all():
        raise ValueError("Nonfinite feature input")
    mean = raw.mean(axis=0)
    centered = raw - mean
    std = np.sqrt(np.mean(centered * centered, axis=0))
    diff = np.diff(raw, axis=0)
    rms = np.sqrt(np.mean(diff * diff, axis=0))
    energy = np.sum(centered * centered, axis=0)
    lag = np.divide(
        np.sum(centered[:-1] * centered[1:], axis=0),
        energy,
        out=np.zeros(3, dtype=np.float32),
        where=energy > 0,
    )
    return np.concatenate(
        [
            mean - bias,
            std,
            rms,
            lag,
            np.array([np.sqrt(np.sum(std * std))], dtype=np.float32),
        ]
    )


def normalized_weights(duration):
    d = np.asarray(duration, dtype=float)
    if d.ndim != 1 or not len(d) or not np.isfinite(d).all() or np.any(d <= 0):
        raise ValueError("Finite positive supervision durations required")
    return d / d.sum()


def fit_scaler(training_x, duration):
    x = np.asarray(training_x, dtype=float)
    w = normalized_weights(duration)
    if len(x) != len(w) or not np.isfinite(x).all():
        raise ValueError("Finite training-only feature matrix required")
    mean = np.sum(x * w[:, None], axis=0)
    std = np.sqrt(np.sum((x - mean) ** 2 * w[:, None], axis=0))
    std[std < 1e-12] = 1
    return mean.astype(np.float32), std.astype(np.float32)


def transform(x, mean, scale):
    return (np.asarray(x, dtype=np.float32) - mean) / scale


def fit_ridge(training_x, training_y, duration, alpha):
    if alpha < 0 or not np.isfinite(alpha):
        raise ValueError("Finite nonnegative ridge penalty required")
    x = np.column_stack([training_x, np.ones(len(training_x))]).astype(float)
    y = np.asarray(training_y, dtype=float)
    w = normalized_weights(duration)
    if (
        len(y) != len(x)
        or len(w) != len(x)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Finite paired training inputs required")
    penalty = np.eye(x.shape[1]) * alpha
    penalty[-1, -1] = 0  # Intercept is not penalized.
    return np.linalg.lstsq(x.T @ (w[:, None] * x) + penalty, x.T @ (w * y), rcond=None)[
        0
    ]


def ridge_predict(x, coefficients):
    return np.asarray(x, dtype=float) @ coefficients[:-1] + coefficients[-1]


def integration_state(times, acceleration, calibration_end):
    """Causal zero-order-hold trajectory initialized once at earlier calibration end.

    State at t uses measured accelerations at or before t, with no future-stop
    correction or interpolation of acceleration between observations.
    """
    times, acceleration = np.asarray(times, float), np.asarray(acceleration, float)
    if (
        times.ndim != 1
        or acceleration.shape != times.shape
        or len(times) < 2
        or not np.isfinite(times).all()
        or not np.isfinite(acceleration).all()
        or np.any(np.diff(times) <= 0)
        or not times[0] <= calibration_end < times[-1]
    ):
        raise ValueError(
            "Ordered finite acquisition samples and in-domain calibration end required"
        )
    t = np.r_[calibration_end, times[times > calibration_end]]
    a = acceleration[np.searchsorted(times, t, side="right") - 1]
    dt = np.diff(t)
    v = np.r_[0.0, np.cumsum(a[:-1] * dt)]
    s = np.r_[0.0, np.cumsum(v[:-1] * dt + 0.5 * a[:-1] * dt * dt)]
    return t, a, v, s


def position_at(state, query):
    t, a, v, s = state
    q = np.asarray(query, dtype=float)
    if not np.isfinite(q).all() or np.any(q < t[0]) or np.any(q > t[-1]):
        raise ValueError("Integration query outside recorded causal state")
    i = np.searchsorted(t, q, side="right") - 1
    dt = q - t[i]
    return s[i] + v[i] * dt + 0.5 * a[i] * dt * dt


def initialize_mlp(inputs, seed, output_bias):
    rng = np.random.default_rng(seed)
    result = []
    for fan_in, fan_out in [(inputs, 16), (16, 16), (16, 1)]:
        sd = np.sqrt(2 / fan_in) if fan_out != 1 else 0.01
        result.extend(
            [
                rng.normal(0, sd, (fan_in, fan_out)).astype(np.float32),
                np.zeros(fan_out, dtype=np.float32),
            ]
        )
    result[-1][0] = output_bias
    return result


def mlp_predict(parameters, x):
    x = np.asarray(x, dtype=parameters[0].dtype)
    h1 = np.maximum(x @ parameters[0] + parameters[1], 0)
    h2 = np.maximum(h1 @ parameters[2] + parameters[3], 0)
    return (h2 @ parameters[4] + parameters[5])[:, 0]


def mlp_loss_grad(parameters, x, y, duration, l2=1e-5):
    """Signed speed objective; output clipping belongs to evaluation, not training."""
    dtype = parameters[0].dtype
    x, y = np.asarray(x, dtype=dtype), np.asarray(y, dtype=dtype)
    weight = normalized_weights(duration).astype(dtype)
    z1 = x @ parameters[0] + parameters[1]
    h1 = np.maximum(z1, 0)
    z2 = h1 @ parameters[2] + parameters[3]
    h2 = np.maximum(z2, 0)
    residual = (h2 @ parameters[4] + parameters[5])[:, 0] - y
    loss = np.sum(weight * residual**2) + l2 * sum(
        np.sum(parameters[i] ** 2) for i in [0, 2, 4]
    )
    dy = (2 * weight * residual)[:, None]
    gw3, gb3 = h2.T @ dy + 2 * l2 * parameters[4], dy.sum(axis=0)
    dz2 = (dy @ parameters[4].T) * (z2 > 0)
    gw2, gb2 = h1.T @ dz2 + 2 * l2 * parameters[2], dz2.sum(axis=0)
    dz1 = (dz2 @ parameters[2].T) * (z1 > 0)
    gw1, gb1 = x.T @ dz1 + 2 * l2 * parameters[0], dz1.sum(axis=0)
    return float(loss), [g.astype(dtype) for g in [gw1, gb1, gw2, gb2, gw3, gb3]]


def selection_key(metrics):
    relative = metrics["moving_mean_absolute_relative_error"]
    absolute = metrics["moving_mean_absolute_error_m"]
    stationary = metrics["stationary_max_false_distance_m"]
    if relative <= 0.1 and stationary <= 0.05:
        return (0, absolute, relative, stationary)
    return (1, max(relative / 0.1, stationary / 0.05), absolute, relative)
