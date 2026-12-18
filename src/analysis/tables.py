"""Rebuild the paper's tables from the aggregated result files."""
import pandas as pd
from .load import aggregate, MODEL_NAMES, REGIMES


def overall_mae(dataset: str, models=None) -> pd.DataFrame:
    """Table II: overall MAE at 15/30/60 min (mean over seeds)."""
    m = aggregate(dataset, "metrics.csv")
    m = m[(m.labelling == "input") & (m.regime == "all")]
    t = m.pivot(index="model", columns="horizon", values="MAE")[["15min", "30min", "60min"]]
    t = t.loc[[k for k in (models or MODEL_NAMES) if k in t.index]]
    return t.rename(index=MODEL_NAMES).round(2)


def regime_mae(dataset: str, horizon: str = "60min", labelling: str = "input") -> pd.DataFrame:
    """Table III: MAE by regime."""
    m = aggregate(dataset, "metrics.csv")
    m = m[(m.labelling == labelling) & (m.horizon == horizon) & (m.regime.isin(REGIMES))]
    t = m.pivot(index="model", columns="regime", values="MAE")[REGIMES]
    t = t.loc[[k for k in MODEL_NAMES if k in t.index]]
    return t.rename(index=MODEL_NAMES).round(2)


def gains(dataset: str, horizon: str = "60min", labelling: str = "input") -> pd.DataFrame:
    """Table IV: relative MAE reduction vs. the fixed graph (%), with std over seed pairs."""
    g = aggregate(dataset, "gains_vs_fixed.csv")
    g = g[(g.labelling == labelling) & (g.horizon == horizon) & (g.regime.isin(REGIMES))]
    g = g.assign(cell=g.gain_pct.round(1).astype(str)
                 + g.apply(lambda r: f"±{r.gain_std:.1f}" if r.pairs > 1 else "", axis=1))
    t = g.pivot(index="model", columns="regime", values="cell")[REGIMES]
    return t.loc[[k for k in MODEL_NAMES if k in t.index]].rename(index=MODEL_NAMES)


def bootstrap(dataset: str, horizon: str = "60min", labelling: str = "input") -> pd.DataFrame:
    """95% block-bootstrap interval of the MAE difference vs. fixed graph (negative = better)."""
    b = aggregate(dataset, "bootstrap_vs_fixed.csv")
    b = b[(b.labelling == labelling) & (b.horizon == horizon)].copy()
    b["significant"] = (b.lo > 0) | (b.hi < 0)
    return b.assign(model=b.model.map(MODEL_NAMES)).round(3)
