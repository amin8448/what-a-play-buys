"""Small statistical helpers used by the audit and later by the reports."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def wilson_interval(made: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion. Returns (0, 0) when n is 0."""
    if n == 0:
        return (0.0, 0.0)
    p = made / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def make_rate_table(
    df: pd.DataFrame, by: str | list[str], outcome: str = "outcome"
) -> pd.DataFrame:
    """Attempts, makes, make rate and Wilson 95% interval per group.

    Nulls in the grouping column are kept as their own row labeled 'null'.
    """
    keys = [by] if isinstance(by, str) else list(by)
    work = df[keys + [outcome]].copy()
    for k in keys:
        work[k] = work[k].astype("object").where(work[k].notna(), "null")
    g = work.groupby(keys, dropna=False)[outcome]
    out = pd.DataFrame({"attempts": g.size(), "makes": g.sum().astype(int)})
    out["make_rate"] = out["makes"] / out["attempts"]
    bounds = [wilson_interval(m, n) for m, n in zip(out["makes"], out["attempts"])]
    out["ci_low"] = [b[0] for b in bounds]
    out["ci_high"] = [b[1] for b in bounds]
    return out.sort_values("attempts", ascending=False).reset_index()


def adjusted_r2(r2: float, n: int, p: int) -> float:
    """Adjusted R squared for n rows and p fitted slopes."""
    if n - p - 1 <= 0:
        return float("nan")
    return 1 - (1 - r2) * (n - 1) / (n - p - 1)


def binary_metrics(y: pd.Series, p: pd.Series, clip: float = 0.01) -> dict[str, float]:
    """Brier score, log loss and AUC for probabilities `p` against 0/1 outcomes `y`.

    Probabilities are clipped to [clip, 1 - clip] before the log loss only.
    """
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

    y_arr = y.astype(int).to_numpy()
    p_arr = p.astype(float).to_numpy()
    return {
        "brier": float(brier_score_loss(y_arr, p_arr)),
        "log_loss": float(log_loss(y_arr, p_arr.clip(clip, 1 - clip))),
        "auc": float(roc_auc_score(y_arr, p_arr)),
    }


def natural_spline_basis(x, knots) -> np.ndarray:
    """Natural (restricted) cubic spline basis: columns x, N_3, ..., N_K for K knots, without the constant.

    The basis is linear beyond the boundary knots and contains x itself, so a
    model with x alone is nested in the spline model (likelihood-ratio test with
    K - 2 degrees of freedom). The nonlinear columns are the truncated-power form
    d_k(x) - d_{K-1}(x), d_k(x) = [(x - t_k)_+^3 - (x - t_K)_+^3] / (t_K - t_k),
    divided by (t_K - t_1)^2 for conditioning.
    """
    x = np.asarray(x, dtype=float)
    t = np.sort(np.asarray(knots, dtype=float))
    k = len(t)
    if k < 3:
        raise ValueError("a natural cubic spline needs at least three knots")

    def d(j: int) -> np.ndarray:
        return (np.clip(x - t[j], 0, None) ** 3 - np.clip(x - t[k - 1], 0, None) ** 3) / (t[k - 1] - t[j])

    scale = (t[k - 1] - t[0]) ** 2
    cols = [x] + [(d(j) - d(k - 2)) / scale for j in range(k - 2)]
    return np.column_stack(cols)
