# Source code

Run everything from the repository root with `python -m src.<script>`.

| File | Role |
|---|---|
| `data.py` | loads METR-LA / PEMS-BAY (h5 + DCRNN adjacency + sensor locations), 70/10/20 chronological split, 12→12 windows, scaler, masking |
| `regimes.py` | regime labels: input (observed hour) and outcome (true future speed); free-flow = 85th percentile of training speeds |
| `models.py` | shared DCRNN-style GRU encoder–decoder with the five spatial operators (`none`, `fixed`, `gat`, `attn`, `adaptive`) |
| `baselines.py` | last value and historical average (same weekday and 5-min slot) |
| `metrics.py` | masked MAE / RMSE / MAPE, per-horizon and per-regime evaluation, error shares, paired block bootstrap |
| `plotstyle.py` | shared figure style |
| `train.py` | trains one model and saves its test predictions (resumable, optional mixed precision) |
| `run_queue.py` | runs a list of training jobs on one GPU with the per-dataset settings used in the paper |
| `evaluate.py` | all metrics, gains vs. fixed graph, error shares, bootstrap intervals, summary and figures |
| `sensitivity.py` | regime-threshold sensitivity (3 × 3 grid) from saved predictions |
| `analyze_attention.py` | attention statistics per regime, attention maps, case study |
| `analysis/` | rebuilds the paper's tables and figures from `results/` (used by the notebooks) |

## Commands used for the paper

```bash
# METR-LA (seeds 0, 1, 2 for none / fixed / gat; seed 0 for attn / adaptive)
# seed 0 of none / fixed / gat: notebooks/exp03_train_seed0.ipynb (same settings)
python -m src.train --dataset metr-la --spatial fixed --seed 0 --epochs 60 --patience 10 --milestones 20 30 40
# PEMS-BAY (seed 0)
python -m src.train --dataset pems-bay --spatial gat --seed 0 --epochs 30 --patience 10 --milestones 15 25 --amp
# evaluation (results/<dataset>/ = results/_aggregate/<dataset>/ in this repository)
python -m src.evaluate --dataset metr-la
python -m src.sensitivity --dataset metr-la
python -m src.analyze_attention --dataset metr-la
```
