"""Traffic regime labelling.

Two labelling modes, both per (sample, sensor):

* input  — uses ONLY the observed hour, so it could be computed at prediction time (deployable).
           Labels describe the state at the moment the forecast is made.
* outcome — uses the true future speed at each horizon, so labels are per (sample, horizon, sensor).
           Useful for analysis ("how well did each model predict jams / big changes?") but not
           available at prediction time.

Regimes (mutually exclusive, checked in this order):
    RAPID     speed changed by >= rapid_mph within 15 minutes        (jam forming or clearing)
    CONGESTED speed below congested_frac x the sensor's free-flow speed
    NORMAL    everything else
    MISSING   no usable reading (excluded from analysis)

Free-flow speed per sensor = 85th percentile of its non-missing training speeds, so the
threshold adapts to each location instead of one fixed mph value for the whole network.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import IN_LEN, OUT_LEN, TrafficData

NORMAL, CONGESTED, RAPID, MISSING = 0, 1, 2, -1
NAMES = {NORMAL: "normal", CONGESTED: "congested", RAPID: "rapid"}


@dataclass
class RegimeConfig:
    congested_frac: float = 0.6     # congested if speed < 60% of free-flow
    rapid_mph: float = 10.0         # input mode: |change over last 15 min| >= 10 mph
    rapid_outcome_mph: float = 15.0 # outcome mode: |future - current| >= 15 mph
    freeflow_pct: float = 85.0
    lag_steps: int = 3              # 3 x 5 min = 15 min


def free_flow_speed(data: TrafficData, pct: float = 85.0) -> np.ndarray:
    end = data.splits["train"][-1] + 1
    sp = data.speed[:end].astype(np.float64)
    sp[sp == 0] = np.nan
    ff = np.nanpercentile(sp, pct, axis=0)
    return np.nan_to_num(ff, nan=np.nanmean(ff)).astype(np.float32)


def _last_valid(window: np.ndarray) -> np.ndarray:
    """window: (S, L, N) -> last non-zero value along L, NaN if none."""
    w = window.astype(np.float32).copy()
    w[w == 0] = np.nan
    # forward-fill along time, then take the last step
    S, L, N = w.shape
    idx = np.where(~np.isnan(w), np.arange(L)[None, :, None], 0)
    np.maximum.accumulate(idx, axis=1, out=idx)
    filled = np.take_along_axis(w, idx, axis=1)
    return filled[:, -1, :], filled


def input_labels(data: TrafficData, split: str, cfg: RegimeConfig = RegimeConfig()) -> np.ndarray:
    """Return labels (S, N) using only the observed input window."""
    ff = free_flow_speed(data, cfg.freeflow_pct)
    a = data.splits[split]
    offs = np.arange(-IN_LEN + 1, 1)
    win = data.speed[a[:, None] + offs[None, :]]                 # (S, 12, N)
    v_now, filled = _last_valid(win)
    v_past = filled[:, -1 - cfg.lag_steps, :]
    change = np.abs(v_now - v_past)

    lab = np.full(v_now.shape, NORMAL, dtype=np.int8)
    lab[v_now < cfg.congested_frac * ff[None, :]] = CONGESTED
    lab[np.nan_to_num(change, nan=0.0) >= cfg.rapid_mph] = RAPID
    lab[np.isnan(v_now)] = MISSING
    return lab


def outcome_labels(data: TrafficData, split: str, cfg: RegimeConfig = RegimeConfig()) -> np.ndarray:
    """Return labels (S, 12, N) using the true future speed at each horizon."""
    ff = free_flow_speed(data, cfg.freeflow_pct)
    a = data.splits[split]
    win = data.speed[a[:, None] + np.arange(-IN_LEN + 1, 1)[None, :]]
    v_now, _ = _last_valid(win)                                     # (S, N)
    fut = data.speed[a[:, None] + np.arange(1, OUT_LEN + 1)[None, :]].astype(np.float32)  # (S, 12, N)

    lab = np.full(fut.shape, NORMAL, dtype=np.int8)
    lab[fut < cfg.congested_frac * ff[None, None, :]] = CONGESTED
    big = np.abs(fut - v_now[:, None, :]) >= cfg.rapid_outcome_mph
    lab[np.nan_to_num(big, nan=False).astype(bool)] = RAPID
    lab[(fut == 0) | np.isnan(v_now)[:, None, :]] = MISSING
    return lab


def regime_share(labels: np.ndarray) -> dict:
    valid = labels != MISSING
    total = valid.sum()
    return {name: float((labels == k).sum() / total) for k, name in NAMES.items()}
