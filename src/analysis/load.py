"""Loaders and labels for the result files in results/."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"

MODEL_NAMES = {
    "last_value": "Last value", "hist_avg": "Historical average", "none": "No graph",
    "fixed": "Fixed graph (DCRNN)", "gat": "Graph attention", "attn": "Full attention",
    "adaptive": "Learned graph",
}
REGIMES = ["normal", "congested", "rapid"]


def aggregate(dataset: str, name: str) -> pd.DataFrame:
    """Read one aggregated result file, e.g. aggregate("metr-la", "metrics.csv")."""
    return pd.read_csv(RESULTS / "_aggregate" / dataset / name)


def experiment(exp: str, name: str) -> pd.DataFrame:
    """Read one file from an experiment folder, e.g. experiment("exp03_controlled_models", "metr-la_metrics.csv")."""
    return pd.read_csv(RESULTS / exp / name)
