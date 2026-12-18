"""Evaluate baselines + every trained run, broken down by horizon and traffic regime.

    python -m src.evaluate --dataset metr-la --runs runs/metr-la --out results/metr-la

--runs is a folder of run folders named <variant>_s<seed> (e.g. fixed_s0, gat_s1), each with test_pred.npz.
Writes to --out:
    regime_share.csv          share of test data in each regime (input + outcome labelling)
    metrics.csv               model x horizon x regime x labelling, mean and std over seeds
    gains_vs_fixed.csv        relative MAE reduction vs the fixed graph, seed-matched, mean and std
    horizon_mae.csv           MAE at all 12 horizons per model / regime (seed mean)
    error_share.csv           share of each model's total error that falls in each regime
    bootstrap_vs_fixed.csv    MAE difference vs fixed (seed-averaged) with 95% block-bootstrap CI
    summary.md                report-ready markdown tables
    fig_regime_mae.png        60-min MAE per regime per model
    fig_gain_by_horizon.png   relative gain of each learned spatial model over the fixed graph, per horizon
    fig_daily_profile.png     average daily speed and share of congested sensors
"""
from __future__ import annotations

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

from src import plotstyle
from src.baselines import historical_average, last_value
from src.data import DATASETS, dataset_paths, prepare, target_array
from src.metrics import HORIZONS, error_share, evaluate, paired_bootstrap_mae, per_horizon_mae
from src.regimes import NAMES, RegimeConfig, input_labels, outcome_labels, regime_share

ORDER = ["last_value", "hist_avg", "none", "fixed", "gat", "attn", "adaptive"]
BASELINES = ("last_value", "hist_avg")
LEARNED_SPATIAL = ("gat", "attn", "adaptive")
REGS = ["normal", "congested", "rapid"]


def find_runs(root: str) -> dict[str, dict[int, str]]:
    """runs/fixed_s0, runs/fixed_s1 -> {'fixed': {0: path, 1: path}}."""
    groups: dict[str, dict[int, str]] = {}
    for f in sorted(glob.glob(os.path.join(root, "*", "test_pred.npz"))):
        name = os.path.basename(os.path.dirname(f))
        m = re.match(r"(.+)_s(\d+)$", name)
        variant, seed = (m.group(1), int(m.group(2))) if m else (name, 0)
        groups.setdefault(variant, {})[seed] = f
    return groups


def load_all(dataset: str, data_dir: str, runs: str, cfg: RegimeConfig):
    """Returns data, true (S,12,N), input/outcome labels, preds {model: {seed: array}}, model order."""
    paths = dataset_paths(dataset, data_dir)
    data = prepare(paths["h5"], paths["adj"])
    true = target_array(data, "test")
    labels = {"input": input_labels(data, "test", cfg), "outcome": outcome_labels(data, "test", cfg)}
    preds = {"last_value": {0: last_value(data)}, "hist_avg": {0: historical_average(data)}}
    for variant, files in find_runs(runs).items():
        preds[variant] = {s: np.load(f)["pred"] for s, f in sorted(files.items())}
        for s, pr in preds[variant].items():
            assert pr.shape == true.shape, f"{variant}_s{s}: prediction shape {pr.shape} != {true.shape}"
    models = [m for m in ORDER if m in preds] + [m for m in preds if m not in ORDER]
    return data, true, labels, preds, models


def seed_pairs(preds, m, ref="fixed"):
    """Seed-matched (pred_m, pred_ref) pairs. Deterministic baselines pair with every ref seed."""
    if m in BASELINES:
        return [(preds[m][0], preds[ref][s]) for s in preds[ref]]
    common = sorted(set(preds[m]) & set(preds[ref]))
    return [(preds[m][s], preds[ref][s]) for s in common]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=list(DATASETS), default="metr-la")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--runs", default=None, help="default runs/<dataset>")
    p.add_argument("--out", default=None, help="default results/<dataset>")
    p.add_argument("--n_boot", type=int, default=1000)
    p.add_argument("--congested_frac", type=float, default=0.6)
    p.add_argument("--rapid_mph", type=float, default=10.0)
    args = p.parse_args()
    runs = args.runs or f"runs/{args.dataset}"
    out = args.out or f"results/{args.dataset}"
    os.makedirs(out, exist_ok=True)

    cfg = RegimeConfig(congested_frac=args.congested_frac, rapid_mph=args.rapid_mph)
    data, true, labels, preds, models = load_all(args.dataset, args.data_dir, runs, cfg)
    print("models and seeds:", {m: sorted(v) for m, v in preds.items()})

    share = pd.DataFrame([{"labelling": k, **regime_share(v)} for k, v in labels.items()])
    share.to_csv(f"{out}/regime_share.csv", index=False)

    # ---- metrics: mean / std over seeds
    rows = []
    for m in models:
        for lname, lab in labels.items():
            per_seed = [pd.DataFrame(evaluate(pr, true, lab)) for pr in preds[m].values()]
            df = pd.concat(per_seed).groupby(["horizon", "regime"], sort=False)
            mean, std = df[["MAE", "RMSE", "MAPE"]].mean(), df[["MAE", "RMSE", "MAPE"]].std().fillna(0)
            n = df["n"].first()
            for (h, r), row in mean.iterrows():
                rows.append({"model": m, "labelling": lname, "horizon": h, "regime": r,
                             "MAE": row.MAE, "MAE_std": std.loc[(h, r), "MAE"],
                             "RMSE": row.RMSE, "RMSE_std": std.loc[(h, r), "RMSE"],
                             "MAPE": row.MAPE, "n": int(n.loc[(h, r)]), "seeds": len(preds[m])})
    met = pd.DataFrame(rows)
    met.to_csv(f"{out}/metrics.csv", index=False)

    # ---- per-horizon MAE (all 12 steps), seed mean
    hrows = []
    hmae = {}
    for m in models:
        for lname, lab in labels.items():
            arr = np.mean([per_horizon_mae(pr, true, lab) for pr in preds[m].values()], axis=0)
            hmae[(m, lname)] = arr
            for r, rname in enumerate(["all"] + REGS):
                for h in range(arr.shape[1]):
                    hrows.append({"model": m, "labelling": lname, "regime": rname,
                                  "minutes": 5 * (h + 1), "MAE": arr[r, h]})
    pd.DataFrame(hrows).to_csv(f"{out}/horizon_mae.csv", index=False)

    # ---- relative gains vs fixed, seed-matched
    gains = []
    if "fixed" in preds:
        for m in models:
            if m == "fixed":
                continue
            for lname, lab in labels.items():
                pairs = seed_pairs(preds, m)
                if not pairs:
                    continue
                per_pair = [pd.DataFrame(evaluate(a, true, lab)).set_index(["horizon", "regime"])["MAE"]
                            for a, _ in pairs]
                per_ref = [pd.DataFrame(evaluate(b, true, lab)).set_index(["horizon", "regime"])["MAE"]
                           for _, b in pairs]
                g = pd.concat([100 * (r - a) / r for a, r in zip(per_pair, per_ref)], axis=1)
                for (h, r), vals in g.iterrows():
                    gains.append({"model": m, "labelling": lname, "horizon": h, "regime": r,
                                  "gain_pct": vals.mean(), "gain_std": vals.std() if len(vals) > 1 else 0.0,
                                  "pairs": len(vals)})
    gains = pd.DataFrame(gains)
    gains.to_csv(f"{out}/gains_vs_fixed.csv", index=False)

    # ---- share of each model's error per regime (input labelling)
    es = []
    for m in models:
        for hname, hi in HORIZONS.items():
            vals = pd.DataFrame([error_share(pr, true, labels["input"], hi) for pr in preds[m].values()]).mean()
            es.append({"model": m, "horizon": hname, **vals.to_dict()})
    es = pd.DataFrame(es)
    es.to_csv(f"{out}/error_share.csv", index=False)

    # ---- paired bootstrap vs fixed, all seeds pooled
    boot = []
    if "fixed" in preds:
        ref = list(preds["fixed"].values())
        for m in models:
            if m == "fixed":
                continue
            for lname, lab in labels.items():
                for hname, hi in HORIZONS.items():
                    for code, rname in NAMES.items():
                        r = paired_bootstrap_mae(list(preds[m].values()), ref, true, lab, code, hi,
                                                 n_boot=args.n_boot)
                        boot.append({"model": m, "labelling": lname, "horizon": hname, "regime": rname, **r})
    boot = pd.DataFrame(boot)
    boot.to_csv(f"{out}/bootstrap_vs_fixed.csv", index=False)

    write_summary(out, args.dataset, share, met, gains, es, boot, models)
    learned = [m for m in models if m not in BASELINES]
    plot_regime_mae(out, met, learned)
    plot_gain_by_horizon(out, hmae, [m for m in LEARNED_SPATIAL if m in preds])
    plot_daily_profile(out, data, cfg)
    print(open(f"{out}/summary.md").read())


def _fmt(v, s=None):
    return f"{v:.2f}" if not s else f"{v:.2f}±{s:.2f}"


def _lab(m):
    return plotstyle.MODEL_LABELS.get(m, m)


def write_summary(out, dataset, share, met, gains, es, boot, models):
    L = [f"# Results summary ({dataset} test set)", ""]
    seeds = met.groupby("model")["seeds"].first()
    L += ["Seeds per model: " + ", ".join(f"{_lab(m)} {int(seeds[m])}" for m in models), ""]
    L += ["## Share of test data per regime", "", "| Labelling | Normal | Congested | Rapid |", "|---|---|---|---|"]
    for _, r in share.iterrows():
        L.append(f"| {r.labelling} | {r.normal:.1%} | {r.congested:.1%} | {r.rapid:.1%} |")
    L.append("")
    L += ["## Overall accuracy (all regimes), mean±std over seeds", "",
          "| Model | 15 min MAE | 30 min MAE | 60 min MAE | 60 min RMSE |", "|---|---|---|---|---|"]
    a = met[(met.labelling == "input") & (met.regime == "all")]
    for m in models:
        g = a[a.model == m].set_index("horizon")
        sd = lambda h: g.loc[h, "MAE_std"] if g.loc[h, "seeds"] > 1 else None  # noqa: E731
        L.append(f"| {_lab(m)} | {_fmt(g.loc['15min','MAE'], sd('15min'))} | "
                 f"{_fmt(g.loc['30min','MAE'], sd('30min'))} | {_fmt(g.loc['60min','MAE'], sd('60min'))} | "
                 f"{_fmt(g.loc['60min','RMSE'])} |")
    L.append("")
    for lname, desc in [("input", "regime at prediction time (observed hour)"),
                        ("outcome", "regime of the true future speed")]:
        for h in (["15min", "30min", "60min"] if lname == "input" else ["60min"]):
            L += [f"## MAE by regime — {h}, labelled by {desc}", "",
                  "| Model | Normal | Congested | Rapid | Congested ÷ Normal |", "|---|---|---|---|---|"]
            s = met[(met.labelling == lname) & (met.horizon == h)]
            for m in models:
                g = s[s.model == m].set_index("regime")
                sd = lambda r: g.loc[r, "MAE_std"] if g.loc[r, "seeds"] > 1 else None  # noqa: E731
                L.append(f"| {_lab(m)} | {_fmt(g.loc['normal','MAE'], sd('normal'))} | "
                         f"{_fmt(g.loc['congested','MAE'], sd('congested'))} | {_fmt(g.loc['rapid','MAE'], sd('rapid'))} | "
                         f"{g.loc['congested','MAE']/g.loc['normal','MAE']:.1f}× |")
            L.append("")
    if len(gains):
        for lname in ["input", "outcome"]:
            L += [f"## Relative MAE reduction vs fixed graph (%), {lname} labelling, mean±std over seed pairs", "",
                  "| Model | Horizon | All | Normal | Congested | Rapid |", "|---|---|---|---|---|---|"]
            gs = gains[gains.labelling == lname]
            for m in [x for x in models if x not in ("fixed",) + BASELINES]:
                for h in ["15min", "30min", "60min"]:
                    g = gs[(gs.model == m) & (gs.horizon == h)].set_index("regime")
                    if not len(g):
                        continue
                    cell = lambda r: (f"{g.loc[r,'gain_pct']:+.1f}" + (f"±{g.loc[r,'gain_std']:.1f}"  # noqa: E731
                                      if g.loc[r, "pairs"] > 1 else ""))
                    L.append(f"| {_lab(m)} | {h} | {cell('all')} | {cell('normal')} | {cell('congested')} | {cell('rapid')} |")
            L.append("")
    L += ["## Share of total absolute error by regime (60 min, input labelling)", "",
          "| Model | Normal (data / error) | Congested (data / error) | Rapid (data / error) | Congested+rapid error |",
          "|---|---|---|---|---|"]
    for m in models:
        r = es[(es.model == m) & (es.horizon == "60min")].iloc[0]
        L.append(f"| {_lab(m)} | {r.normal_data:.1%} / {r.normal_error:.1%} | {r.congested_data:.1%} / "
                 f"{r.congested_error:.1%} | {r.rapid_data:.1%} / {r.rapid_error:.1%} | "
                 f"{r.congested_error + r.rapid_error:.1%} |")
    L.append("")
    if len(boot):
        L += ["## Difference vs fixed graph (MAE, input labelling, seed-averaged, 95% block-bootstrap CI)", "",
              "Negative = better than fixed. \\* = interval excludes zero.", "",
              "| Model | Horizon | Normal | Congested | Rapid |", "|---|---|---|---|---|"]
        b = boot[boot.labelling == "input"]
        for m in [x for x in models if x != "fixed"]:
            for h in ["15min", "30min", "60min"]:
                g = b[(b.model == m) & (b.horizon == h)].set_index("regime")
                cell = lambda r: (f"{g.loc[r,'diff']:+.2f} [{g.loc[r,'lo']:+.2f}, {g.loc[r,'hi']:+.2f}]"  # noqa: E731
                                  + ("" if g.loc[r, "lo"] <= 0 <= g.loc[r, "hi"] else " *"))
                L.append(f"| {_lab(m)} | {h} | {cell('normal')} | {cell('congested')} | {cell('rapid')} |")
        L.append("")
    with open(f"{out}/summary.md", "w") as f:
        f.write("\n".join(L))


def plot_regime_mae(out, met, models, horizon="60min", labelling="input"):
    if not models:
        return
    plotstyle.apply()
    import matplotlib.pyplot as plt
    s = met[(met.labelling == labelling) & (met.horizon == horizon)]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    w = 0.8 / len(models)
    for i, m in enumerate(models):
        g = s[s.model == m].set_index("regime")
        vals = [g.loc[r, "MAE"] for r in REGS]
        errs = [g.loc[r, "MAE_std"] for r in REGS]
        x = np.arange(len(REGS)) + (i - (len(models) - 1) / 2) * w
        ax.bar(x, vals, w * 0.92, color=plotstyle.MODEL_COLORS.get(m), label=_lab(m),
               yerr=errs if max(errs) > 0 else None, error_kw={"elinewidth": 0.8, "ecolor": plotstyle.INK2})
    ax.set_xticks(range(len(REGS)), [r.capitalize() for r in REGS], color=plotstyle.INK2)
    ax.set_ylabel(f"MAE (mph), {horizon.replace('min', '-min')} ahead")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=2, loc="upper left")
    ax.set_ylim(0, s[s.model.isin(models) & s.regime.isin(REGS)].MAE.max() * 1.45)
    fig.tight_layout()
    fig.savefig(f"{out}/fig_regime_mae.png", dpi=300)
    plt.close(fig)


def plot_gain_by_horizon(out, hmae, models, labelling="input"):
    """Fig. 1: relative MAE reduction over the fixed graph at every horizon, one line per regime."""
    if ("fixed", labelling) not in hmae or not models:
        return
    plotstyle.apply()
    import matplotlib.pyplot as plt
    ref = hmae[("fixed", labelling)]
    minutes = 5 * np.arange(1, ref.shape[1] + 1)
    fig, axes = plt.subplots(1, len(models), figsize=(3.4 * len(models), 2.3), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models):
        gain = 100 * (ref - hmae[(m, labelling)]) / ref
        for r, rname in enumerate(REGS, start=1):
            ax.plot(minutes, gain[r], color=plotstyle.REGIME_COLORS[rname], marker="o", markersize=2.5,
                    label=rname.capitalize())
        ax.axhline(0, color=plotstyle.AXIS, linewidth=0.8)
        ax.set_xlabel("Forecast horizon (min)")
        ax.set_xticks([5, 15, 30, 45, 60])
        ax.set_title(f"{_lab(m)} vs fixed graph", color=plotstyle.INK2)
    axes[0][0].set_ylabel("MAE reduction (%)")
    axes[0][0].legend(loc="best")
    fig.tight_layout()
    fig.savefig(f"{out}/fig_gain_by_horizon.png", dpi=300)
    plt.close(fig)


def plot_daily_profile(out, data, cfg):
    plotstyle.apply()
    import matplotlib.pyplot as plt
    from src.regimes import free_flow_speed
    end = data.splits["train"][-1] + 1
    sp = data.speed[:end].astype(float)
    ff = free_flow_speed(data, cfg.freeflow_pct)
    valid = sp > 0
    cong = (sp < cfg.congested_frac * ff[None, :]) & valid
    weekday = data.dow[:end] < 5
    slot = np.round(data.tod[:end] * 288).astype(int) % 288
    hours = np.arange(288) / 12
    fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.1))
    for wd, lab, col in [(True, "Weekdays", plotstyle.SERIES[0]), (False, "Weekends", plotstyle.SERIES[1])]:
        mean_sp, share = [], []
        for s in range(288):
            sel = (slot == s) & (weekday == wd)
            v = valid[sel]
            mean_sp.append(sp[sel][v].mean() if v.any() else np.nan)
            share.append(cong[sel].sum() / max(v.sum(), 1))
        ax[0].plot(hours, mean_sp, color=col, label=lab)
        ax[1].plot(hours, np.array(share) * 100, color=col, label=lab)
    ax[0].set_ylabel("Mean speed (mph)")
    ax[1].set_ylabel("Congested sensors (%)")
    for a in ax:
        a.set_xlabel("Hour of day")
        a.set_xticks([0, 6, 12, 18, 24])
        a.set_xlim(0, 24)
    ax[0].legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(f"{out}/fig_daily_profile.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
