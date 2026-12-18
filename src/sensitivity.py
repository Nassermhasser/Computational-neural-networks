"""Do the conclusions depend on the regime thresholds? (no training needed, uses saved predictions)

    python -m src.sensitivity --dataset metr-la --runs runs/metr-la --out results/metr-la

Re-labels the test set for every combination of
    congested_frac in {0.5, 0.6, 0.7}   (congested if speed < frac x free-flow speed)
    rapid_mph      in {7.5, 10, 15}     (rapid if |change over 15 min| >= this)
and recomputes, at the chosen horizon, each regime's share of the data, the MAE of every model
(seed mean) and the relative gain of each learned spatial model over the fixed graph.
Outputs: sensitivity.csv, sensitivity.md, fig_sensitivity.png
"""
from __future__ import annotations

import argparse
import itertools
import os

import numpy as np
import pandas as pd

from src.evaluate import LEARNED_SPATIAL, REGS, _lab, load_all
from src import plotstyle
from src.metrics import HORIZONS
from src.regimes import NAMES, RegimeConfig, input_labels, regime_share

CONG = [0.5, 0.6, 0.7]
RAPID = [7.5, 10.0, 15.0]


def regime_mae(pred, true, lab, h):
    t, e = true[:, h], np.abs(pred[:, h] - true[:, h])
    valid = t != 0
    return {name: float(e[valid & (lab == code)].mean()) if (valid & (lab == code)).any() else np.nan
            for code, name in NAMES.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="metr-la")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--runs", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--horizon", default="60min", choices=list(HORIZONS))
    args = p.parse_args()
    runs = args.runs or f"runs/{args.dataset}"
    out = args.out or f"results/{args.dataset}"
    os.makedirs(out, exist_ok=True)

    data, true, _, preds, models = load_all(args.dataset, args.data_dir, runs, RegimeConfig())
    models = [m for m in models if m in ("none", "fixed") + LEARNED_SPATIAL]
    h = HORIZONS[args.horizon]

    rows = []
    for cf, rm in itertools.product(CONG, RAPID):
        lab = input_labels(data, "test", RegimeConfig(congested_frac=cf, rapid_mph=rm))
        share = regime_share(lab)
        mae = {m: pd.DataFrame([regime_mae(pr, true, lab, h) for pr in preds[m].values()]).mean()
               for m in models}
        for m in models:
            row = {"congested_frac": cf, "rapid_mph": rm, "model": m,
                   **{f"share_{r}": share[r] for r in REGS}, **{f"mae_{r}": mae[m][r] for r in REGS}}
            if "fixed" in mae and m != "fixed":
                row.update({f"gain_{r}": 100 * (mae["fixed"][r] - mae[m][r]) / mae["fixed"][r] for r in REGS})
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(f"{out}/sensitivity.csv", index=False)

    L = [f"# Threshold sensitivity ({args.dataset}, {args.horizon}, input labelling)", "",
         "Default thresholds: congested_frac 0.6, rapid_mph 10.", ""]
    for m in [x for x in models if x != "fixed"]:
        g = df[df.model == m]
        L += [f"## {_lab(m)}: relative MAE reduction vs fixed graph (%)", "",
              "| Congested frac | Rapid mph | Share congested | Share rapid | Normal | Congested | Rapid | Hard ÷ normal |",
              "|---|---|---|---|---|---|---|---|"]
        for _, r in g.iterrows():
            hard = (r.gain_congested + r.gain_rapid) / 2
            L.append(f"| {r.congested_frac} | {r.rapid_mph:g} | {r.share_congested:.1%} | {r.share_rapid:.1%} | "
                     f"{r.gain_normal:+.1f} | {r.gain_congested:+.1f} | {r.gain_rapid:+.1f} | "
                     f"{hard / r.gain_normal if r.gain_normal > 0 else float('nan'):.1f}× |")
        L.append("")
    with open(f"{out}/sensitivity.md", "w") as f:
        f.write("\n".join(L))
    print("\n".join(L))
    plot(out, df, [m for m in models if m in LEARNED_SPATIAL])


def plot(out, df, models):
    if not models or "gain_normal" not in df:
        return
    plotstyle.apply()
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(models), figsize=(3.4 * len(models), 2.4), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models):
        g = df[df.model == m].reset_index(drop=True)
        x = np.arange(len(g))
        w = 0.27
        for i, r in enumerate(REGS):
            ax.bar(x + (i - 1) * w, g[f"gain_{r}"], w * 0.92, color=plotstyle.REGIME_COLORS[r], label=r.capitalize())
        ax.set_xticks(x, [f"{c:g}\n{rm:g}" for c, rm in zip(g.congested_frac, g.rapid_mph)], fontsize=6)
        ax.set_xlabel("congested frac / rapid mph", fontsize=7)
        ax.set_title(f"{_lab(m)} vs fixed graph", color=plotstyle.INK2)
        ax.grid(axis="x", visible=False)
        ax.axhline(0, color=plotstyle.AXIS, linewidth=0.8)
    axes[0][0].set_ylabel("MAE reduction (%)")
    axes[0][0].legend(ncol=3, loc="upper left")
    fig.tight_layout()
    fig.savefig(f"{out}/fig_sensitivity.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
