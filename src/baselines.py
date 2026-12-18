"""Non-learned baselines. Both return test predictions of shape (S, 12, N) in mph."""
from __future__ import annotations

import numpy as np

from .data import IN_LEN, OUT_LEN, TrafficData
from .regimes import _last_valid


def last_value(data: TrafficData, split: str = "test") -> np.ndarray:
    """Assume speed stays at the last observed (non-missing) value for the whole hour."""
    a = data.splits[split]
    win = data.speed[a[:, None] + np.arange(-IN_LEN + 1, 1)[None, :]]
    v, _ = _last_valid(win)
    v = np.where(np.isnan(v), data.scaler.mean, v)
    return np.repeat(v[:, None, :], OUT_LEN, axis=1).astype(np.float32)


def historical_average(data: TrafficData, split: str = "test") -> np.ndarray:
    """Average training speed for each sensor at the same weekday and 5-minute slot."""
    end = data.splits["train"][-1] + 1
    slot = (data.dow * 288 + np.round(data.tod * 288).astype(int) % 288)
    sp = data.speed[:end].astype(np.float64)
    sp[sp == 0] = np.nan
    N = data.num_nodes
    table = np.full((7 * 288, N), np.nan)
    for s in range(7 * 288):
        rows = sp[slot[:end] == s]
        if len(rows):
            with np.errstate(all="ignore"):
                table[s] = np.nanmean(rows, axis=0)
    fallback = np.nanmean(sp, axis=0)
    table = np.where(np.isnan(table), fallback[None, :], table)
    a = data.splits[split]
    fut_slots = slot[a[:, None] + np.arange(1, OUT_LEN + 1)[None, :]]
    return table[fut_slots].astype(np.float32)
