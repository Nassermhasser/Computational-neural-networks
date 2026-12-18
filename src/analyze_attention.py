"""What do the learned spatial relationships look like, and do they change with the regime?

    python -m src.analyze_attention --dataset metr-la --runs runs/metr-la --out results/metr-la

For every attention run (gat / attn) the test set is passed through the model and the attention
matrix of each sample is collected. Each row i (= "where sensor i looks") is grouped by sensor i's
input regime, and we report per regime:

    self_weight     attention a sensor puts on itself
    neighbour_mass  attention on physical road-graph neighbours (excluding itself)
    eff_sensors     effective number of sensors attended to = exp(entropy)
    mean_km         attention-weighted straight-line distance to the attended sensors
    corr_road       Pearson correlation between the attention row and the road-graph row

Note: `gat` can only attend to road neighbours and itself, so self_weight + neighbour_mass = 1 by
construction; only `attn` (attention over all sensors) can show attention leaving the road graph.
The learned static graph of `adaptive` runs gets the same statistics (one value, no regimes).

Outputs: attention_by_regime.csv, fig_attention_vs_road.png, fig_attention_case.png (one sensor,
one hour before vs at the start of a jam), attention_case.csv
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src import plotstyle
from src.data import DATASETS, WindowDataset, dataset_paths, load_locations, prepare
from src.models import Seq2Seq, _random_walk
from src.regimes import CONGESTED, NAMES, NORMAL, input_labels


def haversine_matrix(loc: pd.DataFrame) -> np.ndarray:
    lat, lon = np.radians(loc.latitude.values), np.radians(loc.longitude.values)
    dlat, dlon = lat[:, None] - lat[None, :], lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2
    return (2 * 6371 * np.arcsin(np.sqrt(a))).astype(np.float32)


def row_stats(A: torch.Tensor, neigh: torch.Tensor, dist: torch.Tensor, road: torch.Tensor) -> dict:
    """A: (..., N, N) row-stochastic. Returns per-row statistics with shape (..., N)."""
    eye = torch.eye(A.shape[-1], dtype=torch.bool, device=A.device)
    ent = -(A * torch.log(A.clamp_min(1e-12))).sum(-1)
    Ac = A - A.mean(-1, keepdim=True)
    Rc = road - road.mean(-1, keepdim=True)
    corr = (Ac * Rc).sum(-1) / (Ac.norm(dim=-1) * Rc.norm(dim=-1)).clamp_min(1e-12)
    return {
        "self_weight": A.diagonal(dim1=-2, dim2=-1),
        "neighbour_mass": (A * (neigh & ~eye)).sum(-1),
        "eff_sensors": torch.exp(ent),
        "mean_km": (A * dist).sum(-1),
        "corr_road": corr,
    }


def spectral_order(adj: np.ndarray) -> np.ndarray:
    W = np.maximum(adj, adj.T)
    L = np.diag(W.sum(1)) - W
    _, vecs = np.linalg.eigh(L)
    return np.argsort(vecs[:, 1])


def load_model(run_dir, N, adj, device):
    a = json.load(open(os.path.join(run_dir, "run.json")))["args"]
    model = Seq2Seq(a["spatial"], N, adj, a["hidden"], a["layers"], a["K"])
    model.load_state_dict(torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu"))
    return a["spatial"], model.to(device).eval()


def pick_case(labels: np.ndarray, before: int = 12, hold: int = 6):
    """Sensor + sample where a jam starts: normal one hour earlier, congested for the next 30 min."""
    S, N = labels.shape
    best = None
    for n in np.argsort(-(labels == CONGESTED).sum(0)):
        for t in range(before, S - hold):
            if labels[t - before, n] == NORMAL and labels[t - 1, n] == NORMAL and \
                    (labels[t:t + hold, n] == CONGESTED).all():
                best = (int(n), t - before, t)
                break
        if best:
            break
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=list(DATASETS), default="metr-la")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--runs", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--max_batches", type=int, default=0)
    args = p.parse_args()
    runs = args.runs or f"runs/{args.dataset}"
    out = args.out or f"results/{args.dataset}"
    os.makedirs(out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    paths = dataset_paths(args.dataset, args.data_dir)
    data = prepare(paths["h5"], paths["adj"])
    N = data.num_nodes
    loc = load_locations(paths["loc"], data.sensor_ids)
    neigh = torch.from_numpy((data.adj > 0) | (data.adj.T > 0)).to(device)
    dist = torch.from_numpy(haversine_matrix(loc)).to(device)
    road = _random_walk(data.adj).to(device)
    labels = input_labels(data, "test")
    ds = WindowDataset(data, "test")
    loader = DataLoader(ds, batch_size=args.batch, shuffle=False)

    rows, mean_maps, case_models = [], {}, {}
    ref = row_stats(road, neigh, dist, road)
    rows.append({"model": "road graph (fixed)", "run": "-", "regime": "all",
                 **{k: float(v.mean()) for k, v in ref.items()}})

    for run_dir in sorted(glob.glob(os.path.join(runs, "*"))):
        if not (os.path.exists(os.path.join(run_dir, "run.json")) and os.path.exists(os.path.join(run_dir, "best.pt"))):
            continue
        if json.load(open(os.path.join(run_dir, "run.json")))["args"]["spatial"] not in ("gat", "attn", "adaptive"):
            continue
        kind, model = load_model(run_dir, N, data.adj, device)
        run = os.path.basename(run_dir)
        print("analysing", run, flush=True)

        if kind == "adaptive":
            with torch.no_grad():
                A = model.spatial.adjacency()
            st = row_stats(A, neigh, dist, road)
            rows.append({"model": "adaptive", "run": run, "regime": "all (static)",
                         **{k: float(v.mean()) for k, v in st.items()}})
            mean_maps.setdefault("adaptive", A.cpu().numpy())
            continue

        case_models.setdefault(kind, model)
        model.spatial.record = True
        sums = {r: {} for r in list(NAMES.values()) + ["all"]}
        counts = {r: 0 for r in sums}
        amap_sum, amap_cnt, start = torch.zeros(N, N, device=device), 0, 0
        with torch.no_grad():
            for bi, (x, y, ytod) in enumerate(loader):
                if args.max_batches and bi >= args.max_batches:
                    break
                model.spatial(x.to(device))
                A = model.spatial.last_attn.mean(1)           # (B, N, N), average of the 2 heads
                lab = torch.from_numpy(labels[start:start + len(x)]).to(device)
                start += len(x)
                st = row_stats(A, neigh, dist, road)          # each (B, N)
                amap_sum += A.sum(0)
                amap_cnt += len(x)
                for code, rname in list(NAMES.items()) + [(None, "all")]:
                    m = (lab >= 0) if code is None else (lab == code)
                    counts[rname] += int(m.sum())
                    for k, v in st.items():
                        sums[rname][k] = sums[rname].get(k, 0.0) + float(v[m].sum())
        for rname in sums:
            if counts[rname]:
                rows.append({"model": kind, "run": run, "regime": rname,
                             **{k: v / counts[rname] for k, v in sums[rname].items()}})
        mean_maps.setdefault(kind, (amap_sum / amap_cnt).cpu().numpy())

    df = pd.DataFrame(rows)
    df.to_csv(f"{out}/attention_by_regime.csv", index=False)
    agg = df.groupby(["model", "regime"], sort=False).mean(numeric_only=True).round(3)
    print(agg.to_string())
    plot_maps(out, road.cpu().numpy(), mean_maps, spectral_order(data.adj))
    case_study(out, ds, labels, case_models, loc, neigh.cpu().numpy(), dist.cpu().numpy(), device)


def plot_maps(out, road, maps, order, zoom=60):
    """Road graph next to the average learned attention (first `zoom` sensors in spectral order)."""
    panels = [("Road graph (fixed)", road)] + [(plotstyle.MODEL_LABELS.get(k, k), v) for k, v in maps.items()]
    if len(panels) == 1:
        return
    plotstyle.apply()
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, PowerNorm
    cmap = LinearSegmentedColormap.from_list("seq", [plotstyle.SURFACE] + plotstyle.SEQ_BLUE)
    idx = order[:zoom]
    fig, axes = plt.subplots(1, len(panels), figsize=(1.75 * len(panels), 1.95))
    for ax, (title, M) in zip(np.atleast_1d(axes), panels):
        sub = M[np.ix_(idx, idx)]
        ax.imshow(sub, cmap=cmap, norm=PowerNorm(0.5, vmin=0, vmax=max(sub.max(), 1e-6)), interpolation="nearest")
        ax.set_title(title, fontsize=7, color=plotstyle.INK2)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(True); s.set_color(plotstyle.AXIS)
    fig.supxlabel(f"attended sensor (first {zoom}, ordered along the network)", fontsize=6.5, color=plotstyle.MUTED)
    fig.supylabel("sensor", fontsize=6.5, color=plotstyle.MUTED)
    fig.tight_layout()
    fig.savefig(f"{out}/fig_attention_vs_road.png", dpi=300)
    plt.close(fig)


def case_study(out, ds, labels, models, loc, neigh, dist, device):
    """Map of one sensor's attention one hour before a jam and when it starts."""
    if not models:
        return
    case = pick_case(labels)
    if case is None:
        print("no clean congestion onset found for the case study")
        return
    n, t_before, t_during = case
    times = ds.anchors[[t_before, t_during]]
    rows, maps = [], {}
    for kind, model in models.items():
        x = torch.stack([ds[t_before][0], ds[t_during][0]]).to(device)
        with torch.no_grad():
            model.spatial(x)
            A = model.spatial.last_attn.mean(1)[:, n].cpu().numpy()   # (2, N): where sensor n looks
        maps[kind] = A
        for j, when in enumerate(["1 h before", "jam start"]):
            a = A[j]
            rows.append({"model": kind, "when": when, "sensor": loc.index[n], "self_weight": a[n],
                         "neighbour_mass": a[neigh[n] & (np.arange(len(a)) != n)].sum(),
                         "mean_km": float((a * dist[n]).sum()), "eff_sensors": float(np.exp(-(a * np.log(np.clip(a, 1e-12, 1))).sum())),
                         "top5_sensors": ",".join(loc.index[np.argsort(-a)[:5]])})
    pd.DataFrame(rows).to_csv(f"{out}/attention_case.csv", index=False)
    print(pd.DataFrame(rows).drop(columns="top5_sensors").round(3).to_string(index=False))

    plotstyle.apply()
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(maps), 2, figsize=(5.2, 2.3 * len(maps)), squeeze=False)
    lon, lat = loc.longitude.values, loc.latitude.values
    for r, (kind, A) in enumerate(maps.items()):
        vmax = A.max()
        for c, when in enumerate(["1 h before (normal)", "jam start (congested)"]):
            ax = axes[r][c]
            ax.scatter(lon, lat, s=3, color=plotstyle.GRID, zorder=1)
            a = A[c]
            k = a > 0.005
            sc = ax.scatter(lon[k], lat[k], s=8 + 120 * a[k] / vmax, c=a[k], cmap="Blues", vmin=0, vmax=vmax,
                            edgecolors=plotstyle.INK2, linewidths=0.3, zorder=2)
            ax.scatter(lon[n], lat[n], marker="*", s=70, color=plotstyle.SERIES[1], zorder=3)
            ax.set_title(f"{plotstyle.MODEL_LABELS.get(kind, kind)}, {when}", fontsize=7, color=plotstyle.INK2)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.suptitle(f"Where sensor {loc.index[n]} (star) looks; {pd.Timestamp(ds_time(ds, times[0])):%a %d %b %H:%M} "
                 f"vs {pd.Timestamp(ds_time(ds, times[1])):%H:%M}", fontsize=7, color=plotstyle.MUTED)
    fig.tight_layout()
    fig.savefig(f"{out}/fig_attention_case.png", dpi=300)
    plt.close(fig)


def ds_time(ds, anchor):
    return ds.times[int(anchor)]


if __name__ == "__main__":
    main()
