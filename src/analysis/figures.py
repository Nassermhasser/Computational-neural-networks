"""Paper figures built from results/_aggregate. Run: python -m src.analysis.figures"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .load import RESULTS, ROOT

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888",
    "axes.linewidth": 0.6, "grid.color": "#e3e3e3", "grid.linewidth": 0.5})
COLORS = {"normal": "#257de0", "congested": "#f47230", "rapid": "#00b894"}


def gain_by_horizon(dataset, models, titles, out, height=1.55):
    """Fig. 3: relative MAE reduction vs. fixed graph at each horizon, by regime (observed-hour labels)."""
    h = pd.read_csv(RESULTS / "_aggregate" / dataset / "horizon_mae.csv")
    h = h[h.labelling == "input"]
    fx = h[h.model == "fixed"].set_index(["regime", "minutes"]).MAE
    fig, axs = plt.subplots(1, len(models), figsize=(3.5, height), sharey=True, squeeze=False)
    for ax, m, t in zip(axs[0], models, titles):
        mm = h[h.model == m].set_index(["regime", "minutes"]).MAE
        for r, c in COLORS.items():
            g = 100 * (1 - mm.loc[r] / fx.loc[r])
            ax.plot(g.index, g.values, color=c, lw=1.2, marker="o", ms=2.2, label=r.capitalize())
        ax.axhline(0, color="#888", lw=0.6); ax.set_title(t, pad=3); ax.grid(True, axis="y")
        ax.set_xticks([15, 30, 45, 60]); ax.set_xlabel("Horizon (min)")
    axs[0][0].set_ylabel("MAE reduction vs.\nfixed graph (%)")
    axs[0][0].legend(frameon=False, loc="lower right", handlelength=1.2, borderaxespad=0.2)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(out, dpi=600, facecolor="white")
    return fig


if __name__ == "__main__":
    out = ROOT / "documentation" / "paper" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    gain_by_horizon("metr-la", ["gat", "attn", "adaptive"], ["Graph attention", "Full attention", "Learned graph"],
                    out / "fig_gain_horizon_metrla.png")
    print("saved to", out)
