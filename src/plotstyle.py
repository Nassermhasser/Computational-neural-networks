"""Shared matplotlib style for report figures (validated colour-blind-safe categorical palette)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

# fixed colour per model, so a model keeps its colour in every figure
MODEL_COLORS = {"none": SERIES[0], "fixed": SERIES[1], "gat": SERIES[2], "attn": SERIES[3],
                "adaptive": SERIES[4], "last_value": SERIES[5], "hist_avg": SERIES[6]}
REGIME_COLORS = {"normal": SERIES[0], "congested": SERIES[1], "rapid": SERIES[6]}
MODEL_LABELS = {"none": "No graph", "fixed": "Fixed graph (DCRNN)", "gat": "Graph attention",
                "attn": "Full attention", "adaptive": "Learned graph",
                "last_value": "Last value", "hist_avg": "Historical avg."}


def apply():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False,
        "axes.spines.right": False, "font.size": 8, "axes.titlesize": 9, "legend.frameon": False,
        "legend.fontsize": 7, "lines.linewidth": 2, "figure.dpi": 150,
    })
