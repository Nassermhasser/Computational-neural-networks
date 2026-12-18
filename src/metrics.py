"""Masked metrics, per-horizon and per-regime evaluation, and paired bootstrap tests.

All metrics ignore missing ground truth (speed == 0), following DCRNN.
Note: MAPE divides by the true speed, so it inflates in congestion (low speeds). Use MAE/RMSE
for comparisons ACROSS regimes; MAPE is only fair for comparing models WITHIN one regime.
"""
from __future__ import annotations

import numpy as np
import torch

from .regimes import NAMES

HORIZONS = {"15min": 2, "30min": 5, "60min": 11}  # index into the 12 output steps


def masked_mae_loss(pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    mask = (true != 0).float()
    mask = mask / mask.mean().clamp_min(1e-8)
    loss = torch.abs(pred - true) * mask
    return torch.nan_to_num(loss).mean()


def _metrics(err: np.ndarray, true: np.ndarray) -> dict:
    if err.size == 0:
        return {"MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan, "n": 0}
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAPE": float(np.mean(np.abs(err) / true) * 100),
        "n": int(err.size),
    }


def evaluate(pred: np.ndarray, true: np.ndarray, labels: np.ndarray | None = None) -> list[dict]:
    """pred/true: (S, 12, N). labels: None, (S, N) input labels, or (S, 12, N) outcome labels.

    Returns rows: {horizon, regime, MAE, RMSE, MAPE, n}.
    """
    rows = []
    if labels is not None and labels.ndim == 2:
        labels = np.broadcast_to(labels[:, None, :], true.shape)
    for hname, h in list(HORIZONS.items()) + [("avg", None)]:
        sl = slice(None) if h is None else slice(h, h + 1)
        p, t = pred[:, sl], true[:, sl]
        valid = t != 0
        groups = {"all": valid}
        if labels is not None:
            lab = labels[:, sl]
            for k, name in NAMES.items():
                groups[name] = valid & (lab == k)
        for gname, m in groups.items():
            rows.append({"horizon": hname, "regime": gname, **_metrics(p[m] - t[m], t[m])})
    return rows


def per_horizon_mae(pred: np.ndarray, true: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """MAE at each of the 12 steps for [all, normal, congested, rapid] -> array (4, 12)."""
    if labels.ndim == 2:
        labels = np.broadcast_to(labels[:, None, :], true.shape)
    valid = true != 0
    err = np.abs(pred - true)
    out = np.full((4, true.shape[1]), np.nan)
    for r, code in enumerate([None] + list(NAMES)):
        m = valid if code is None else valid & (labels == code)
        cnt = m.sum((0, 2))
        out[r] = np.where(m, err, 0).sum((0, 2)) / np.maximum(cnt, 1)
    return out


def error_share(pred: np.ndarray, true: np.ndarray, labels: np.ndarray, horizon_idx: int) -> dict:
    """Share of the total absolute error (and of the readings) that falls in each regime."""
    if labels.ndim == 3:
        labels = labels[:, horizon_idx]
    t = true[:, horizon_idx]
    e = np.abs(pred[:, horizon_idx] - t)
    valid = (t != 0) & (labels >= 0)
    tot_e, tot_n = e[valid].sum(), valid.sum()
    out = {}
    for code, name in NAMES.items():
        m = valid & (labels == code)
        out[f"{name}_data"] = float(m.sum() / tot_n)
        out[f"{name}_error"] = float(e[m].sum() / tot_e)
    return out


def paired_bootstrap_mae(pred_a, pred_b, true, labels, regime_code, horizon_idx,
                         n_boot=1000, block=12, seed=0):
    """MAE(a) - MAE(b) in one regime at one horizon, with a 95% block-bootstrap CI.

    pred_a / pred_b may be single arrays or lists of arrays (one per training seed); with lists the
    difference is the seed-averaged MAE difference, so the interval reflects test-set sampling
    uncertainty of that average (seed-to-seed spread is reported separately as a std).
    Resamples blocks of consecutive samples (default 12 = 1 hour) to respect autocorrelation.
    Negative difference = model a is better.
    """
    pred_a = pred_a if isinstance(pred_a, (list, tuple)) else [pred_a]
    pred_b = pred_b if isinstance(pred_b, (list, tuple)) else [pred_b]
    if labels.ndim == 3:
        labels = labels[:, horizon_idx]
    t = true[:, horizon_idx]
    m = (t != 0) & (labels == regime_code)
    ea = np.mean([np.where(m, np.abs(p[:, horizon_idx] - t), 0).sum(1) for p in pred_a], axis=0)
    eb = np.mean([np.where(m, np.abs(p[:, horizon_idx] - t), 0).sum(1) for p in pred_b], axis=0)
    cnt = m.sum(1)
    S = len(cnt)
    if cnt.sum() == 0:
        return {"diff": np.nan, "lo": np.nan, "hi": np.nan, "n": 0}
    point = ea.sum() / cnt.sum() - eb.sum() / cnt.sum()
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(S / block))
    starts_all = np.arange(0, S - block + 1)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.choice(starts_all, n_blocks)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:S]
        c = cnt[idx].sum()
        diffs[i] = (ea[idx].sum() - eb[idx].sum()) / max(c, 1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(point), "lo": float(lo), "hi": float(hi), "n": int(cnt.sum())}
