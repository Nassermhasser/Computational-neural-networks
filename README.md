# When Does Spatial Structure Matter? A Regime-Based Analysis of Attention and Fixed-Adjacency GNNs for Traffic Forecasting

Nasser Mhasser, El Mehdi Ouassif — School of Science and Engineering, Al Akhawayn University in Ifrane

We compare spatial operators for traffic forecasting (no graph, fixed road graph / DCRNN, graph attention,
full attention, learned static graph) that share one recurrent backbone, and evaluate them separately in
normal, congested and rapidly changing traffic on METR-LA and PEMS-BAY.

**Paper:** [`documentation/paper/Mhasser_Ouassif_Final_Paper_IEEE.pdf`](documentation/paper/Mhasser_Ouassif_Final_Paper_IEEE.pdf)
(Word source: [`.docx`](documentation/paper/Mhasser_Ouassif_Final_Paper_IEEE.docx))  
**Slides:** [`documentation/presentation/When_Does_Spatial_Structure_Matter_Final_presentation.pdf`](documentation/presentation/When_Does_Spatial_Structure_Matter_Final_presentation.pdf)

## Experiments

Prefixes follow the order of the experiments in the paper.

| Experiment | What it does | Paper | Data | Prompts | Notebook | Results |
|---|---|---|---|---|---|---|
| `exp01_regime_labelling` | Traffic regimes: share of normal / congested / rapid readings, daily profile | III-B, Fig. 1 | [`data/`](data/) (METR-LA, PEMS-BAY) | none ([why](prompts/README.md)) | [`exp01_regime_labelling_analysis.ipynb`](notebooks/exp01_regime_labelling_analysis.ipynb) | [`results/exp01_regime_labelling/`](results/exp01_regime_labelling/) |
| `exp02_baselines` | Naive baselines: last value and historical average (both datasets) | IV-A, Tables II–III | [`data/`](data/) (METR-LA, PEMS-BAY) | none ([why](prompts/README.md)) | [`exp02_baselines_analysis.ipynb`](notebooks/exp02_baselines_analysis.ipynb) | [`results/exp02_baselines/`](results/exp02_baselines/) |
| `exp03_controlled_models` | No graph vs. fixed graph (DCRNN) vs. graph attention on METR-LA, 3 seeds | IV-A to IV-C, Tables II–IV, Fig. 2 | [`data/`](data/) (METR-LA) | none ([why](prompts/README.md)) | [`exp03_controlled_models_analysis.ipynb`](notebooks/exp03_controlled_models_analysis.ipynb) + [training seed 0](notebooks/exp03_train_seed0.ipynb), [seeds 1–2](notebooks/exp03_exp04_exp07_train_and_evaluate_kaggle.ipynb) | [`results/exp03_controlled_models/`](results/exp03_controlled_models/) |
| `exp04_spatial_variants` | Full attention and learned static graph on METR-LA (1 seed) | IV-D, Tables II–IV, Fig. 2 | [`data/`](data/) (METR-LA) | none ([why](prompts/README.md)) | [`exp04_spatial_variants_analysis.ipynb`](notebooks/exp04_spatial_variants_analysis.ipynb) + [training](notebooks/exp03_exp04_exp07_train_and_evaluate_kaggle.ipynb) | [`results/exp04_spatial_variants/`](results/exp04_spatial_variants/) |
| `exp05_threshold_sensitivity` | Regime threshold sensitivity on METR-LA (3×3 grid) | IV-E | [`data/`](data/) (METR-LA) | none ([why](prompts/README.md)) | [`exp05_threshold_sensitivity_analysis.ipynb`](notebooks/exp05_threshold_sensitivity_analysis.ipynb) | [`results/exp05_threshold_sensitivity/`](results/exp05_threshold_sensitivity/) |
| `exp06_attention_analysis` | Where attention looks per regime; case study of sensor 717453 | IV-F, Table V, Fig. 3 | [`data/`](data/) (METR-LA) | none ([why](prompts/README.md)) | [`exp06_attention_analysis_analysis.ipynb`](notebooks/exp06_attention_analysis_analysis.ipynb) | [`results/exp06_attention_analysis/`](results/exp06_attention_analysis/) |
| `exp07_pems_bay` | Generalization: no graph / fixed graph / graph attention on PEMS-BAY (1 seed) | IV-G, Tables II–IV | [`data/`](data/) (PEMS-BAY) | none ([why](prompts/README.md)) | [`exp07_pems_bay_analysis.ipynb`](notebooks/exp07_pems_bay_analysis.ipynb) + [training](notebooks/exp03_exp04_exp07_train_and_evaluate_kaggle.ipynb) | [`results/exp07_pems_bay/`](results/exp07_pems_bay/) |

## Main results (60-minute MAE reduction vs. fixed graph, %)

| | Normal | Congested | Rapid |
|---|---|---|---|
| Graph attention, METR-LA (3 seeds) | 1.8 ± 0.3 | 3.4 ± 1.0 | 3.3 ± 0.7 |
| Full attention, METR-LA (1 seed) | 3.7 | 6.1 | 5.5 |
| Learned graph, METR-LA (1 seed) | 1.6 | 0.4 (n.s.) | 1.0 (n.s.) |
| No graph, METR-LA (3 seeds) | −19.6 ± 0.5 | −27.8 ± 1.2 | −27.4 ± 0.4 |
| Graph attention, PEMS-BAY (1 seed) | 1.3 | 0.6 (n.s.) | −0.6 (n.s.) |

n.s.: 95% block-bootstrap interval includes zero.

## Repository layout

```
data/            raw/ and processed/ (not committed) + download instructions
prompts/         no LLM prompts are part of the method; GenAI writing support is documented here
notebooks/       expXX_*_analysis.ipynb (one per experiment) + the Kaggle/Colab training and evaluation notebook
src/             data, regimes, models, training, evaluation, sensitivity and attention analysis; analysis/ for the paper
results/         one folder per experiment (CSV + figures); _aggregate/ holds the full original outputs
documentation/   paper/ (Word source, PDF, figures, references.bib) and presentation/ (slides, PDF)
```

## Reproduce

**Tables and figures from the saved results** (CPU, a few seconds):

```bash
pip install -r requirements.txt
jupyter lab notebooks/          # any expXX_*_analysis notebook
python -m src.analysis.figures  # regenerates Fig. 2 of the paper
```

**Training and evaluation** (GPU): see [`src/README.md`](src/README.md) for the exact commands, or run
[`notebooks/exp03_exp04_exp07_train_and_evaluate_kaggle.ipynb`](notebooks/exp03_exp04_exp07_train_and_evaluate_kaggle.ipynb)
on Kaggle or Colab (it downloads the data, trains the queued models and runs the full evaluation).
METR-LA: up to 60 epochs, LR steps 20/30/40, early stopping (patience 10). PEMS-BAY: up to 30 epochs, LR steps 15/25,
mixed precision. Seed 0 of the METR-LA no-graph, fixed-graph and graph-attention models was trained earlier with
[`notebooks/exp03_train_seed0.ipynb`](notebooks/exp03_train_seed0.ipynb), which has the same model, loss and training
settings; its single-seed results are kept in `results/exp03_controlled_models/seed0_only_oct2026/`.

## Trained models and test predictions

Not stored in this repository because of their size. Download: **[ADD DRIVE LINK HERE]**

| File | Trained with | Runs (`<model>_s<seed>`) |
|---|---|---|
| `runs/` | [`exp03_train_seed0.ipynb`](notebooks/exp03_train_seed0.ipynb) | METR-LA `none_s0`, `fixed_s0`, `gat_s0` |
| `runs_A.zip` | [Kaggle notebook](notebooks/exp03_exp04_exp07_train_and_evaluate_kaggle.ipynb), mode A | METR-LA `gat_s1`, `gat_s2`, `fixed_s1`, `fixed_s2` |
| `runs_B.zip` | same notebook, mode B | PEMS-BAY `gat_s0`, `fixed_s0`, `none_s0`; METR-LA `attn_s0`, `adaptive_s0`, `none_s2` |
| `runs_N.zip` | same notebook on Colab | METR-LA `none_s1` |

Each run folder holds `best.pt` (weights), `test_pred.npz` (test predictions, shape samples × 12 × sensors, mph),
`run.json` (settings, training history, test metrics) and `train.log`. To re-run the evaluation, unzip all runs into
`runs/<dataset>/` and run `python -m src.evaluate --dataset metr-la` (see [`src/README.md`](src/README.md)).

## Data

METR-LA and PEMS-BAY from the DCRNN release (Li et al., ICLR 2018). See [`data/README.md`](data/README.md).
