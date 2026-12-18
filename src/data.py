"""Data loading for METR-LA / PEMS-BAY.

Dataset files (see DATASETS): speed h5, DCRNN adjacency pickle and sensor-location csv.

Produces sliding windows of 12 past steps -> 12 future steps (5-min data = 1 hour in, 1 hour out),
split chronologically 70/10/20 like DCRNN. Missing readings are stored as 0 in the raw files and are
masked out of every loss and metric.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

IN_LEN = 12
OUT_LEN = 12

DATASETS = {
    "metr-la": {"h5": "metr-la.h5", "adj": "adj_mx.pkl", "loc": "graph_sensor_locations.csv"},
    "pems-bay": {"h5": "pems-bay.h5", "adj": "adj_mx_bay.pkl", "loc": "graph_sensor_locations_bay.csv"},
}


def dataset_paths(name: str, data_dir: str = "data") -> dict:
    return {k: f"{data_dir}/{v}" for k, v in DATASETS[name].items()}


def load_locations(path: str, sensor_ids: list[str]) -> pd.DataFrame:
    """Sensor coordinates in graph order. The METR-LA file has a header, the PEMS-BAY one does not."""
    df = pd.read_csv(path)
    if "latitude" not in df.columns:
        df = pd.read_csv(path, header=None, names=["sensor_id", "latitude", "longitude"])
    df["sensor_id"] = df["sensor_id"].astype(str)
    return df.drop_duplicates("sensor_id").set_index("sensor_id").loc[sensor_ids]


def load_speed_h5(path: str) -> pd.DataFrame:
    """Read metr-la.h5 / pems-bay.h5.

    The files were written by an old pandas version, so newer pandas sometimes fails to read them.
    Reading the underlying arrays with h5py works everywhere.
    """
    try:
        return pd.read_hdf(path)
    except Exception:
        with h5py.File(path, "r") as f:
            g = f[list(f.keys())[0]]
            cols = [c.decode() if isinstance(c, bytes) else str(c) for c in g["axis0"][:]]
            idx = pd.to_datetime(g["axis1"][:])
            values = g["block0_values"][:]
        return pd.DataFrame(values, index=idx, columns=cols)


def load_adj(path: str) -> tuple[list[str], np.ndarray]:
    """Load DCRNN's adj_mx.pkl: (sensor_ids, id_to_index, weighted adjacency)."""
    with open(path, "rb") as f:
        sensor_ids, _, adj = pickle.load(f, encoding="latin1")
    return [str(s) for s in sensor_ids], adj.astype(np.float32)


@dataclass
class Scaler:
    mean: float
    std: float

    def transform(self, x):
        return (x - self.mean) / self.std

    def inverse(self, x):
        return x * self.std + self.mean


@dataclass
class TrafficData:
    speed: np.ndarray          # (T, N) raw speed in mph, 0 = missing
    tod: np.ndarray            # (T,) time of day in [0, 1)
    dow: np.ndarray            # (T,) day of week 0..6
    times: pd.DatetimeIndex
    sensor_ids: list[str]
    adj: np.ndarray            # (N, N)
    scaler: Scaler
    splits: dict               # name -> array of window "anchor" indices t (last observed step)

    @property
    def num_nodes(self) -> int:
        return self.speed.shape[1]


def prepare(h5_path: str, adj_path: str, train_frac=0.7, val_frac=0.1) -> TrafficData:
    df = load_speed_h5(h5_path)
    df.columns = [str(c) for c in df.columns]  # PEMS-BAY stores sensor ids as integers
    sensor_ids, adj = load_adj(adj_path)
    if list(df.columns) != sensor_ids:  # align column order with the graph
        df = df[sensor_ids]
    speed = df.values.astype(np.float32)
    n_nan = int(np.isnan(speed).sum())
    if n_nan:  # some copies store gaps (e.g. the daylight-saving hour) as NaN instead of 0
        print(f"note: {n_nan} NaN readings treated as missing (set to 0)")
        speed = np.nan_to_num(speed, nan=0.0, posinf=0.0, neginf=0.0)
    times = df.index
    tod = ((times.hour * 60 + times.minute) / 1440.0).values.astype(np.float32)
    dow = times.dayofweek.values.astype(np.int64)

    # anchors t: inputs are t-11..t, targets are t+1..t+12
    anchors = np.arange(IN_LEN - 1, len(speed) - OUT_LEN)
    n = len(anchors)
    n_train, n_val = round(n * train_frac), round(n * val_frac)
    splits = {
        "train": anchors[:n_train],
        "val": anchors[n_train:n_train + n_val],
        "test": anchors[n_train + n_val:],
    }
    # scaler fitted on non-missing training-period readings only
    train_end = splits["train"][-1] + 1
    train_vals = speed[:train_end]
    train_vals = train_vals[train_vals > 0]
    scaler = Scaler(float(train_vals.mean()), float(train_vals.std()))
    return TrafficData(speed, tod, dow, times, sensor_ids, adj, scaler, splits)


class WindowDataset(Dataset):
    """Returns x: (12, N, 2) [scaled speed, time of day], y: (12, N) raw speed, ytod: (12,)."""

    def __init__(self, data: TrafficData, split: str):
        self.anchors = data.splits[split]
        self.times = data.times
        speed_scaled = data.scaler.transform(data.speed)
        speed_scaled[data.speed == 0] = 0.0  # missing inputs -> mean value after scaling
        self.x_speed = torch.from_numpy(speed_scaled.astype(np.float32))
        self.y_speed = torch.from_numpy(data.speed)
        self.tod = torch.from_numpy(data.tod)
        self.N = data.num_nodes

    def __len__(self):
        return len(self.anchors)

    def __getitem__(self, i):
        t = int(self.anchors[i])
        xs = self.x_speed[t - IN_LEN + 1:t + 1]                       # (12, N)
        xt = self.tod[t - IN_LEN + 1:t + 1, None].expand(-1, self.N)  # (12, N)
        x = torch.stack([xs, xt], dim=-1)
        y = self.y_speed[t + 1:t + 1 + OUT_LEN]
        ytod = self.tod[t + 1:t + 1 + OUT_LEN]
        return x, y, ytod


def target_array(data: TrafficData, split: str) -> np.ndarray:
    """Ground truth for a split as (S, 12, N)."""
    a = data.splits[split]
    offs = np.arange(1, OUT_LEN + 1)
    return data.speed[a[:, None] + offs[None, :]]
