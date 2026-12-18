# Results summary (METR-LA test set)

## Share of test data per regime

| Labelling | Normal | Congested | Rapid |
|---|---|---|---|
| input | 84.5% | 8.6% | 6.9% |
| outcome | 85.5% | 8.7% | 5.8% |

## Overall accuracy (all regimes)

| Model | 15 min MAE | 30 min MAE | 60 min MAE | 60 min RMSE |
|---|---|---|---|---|
| Last value | 3.50 | 4.21 | 5.39 | 10.31 |
| Historical avg. | 4.19 | 4.19 | 4.19 | 7.85 |
| No graph | 3.01 | 3.62 | 4.49 | 9.04 |
| Fixed graph (DCRNN) | 2.71 | 3.15 | 3.68 | 7.63 |
| Graph attention | 2.64 | 3.06 | 3.58 | 7.51 |

## MAE by regime — 15min, labelled by regime at prediction time (observed hour)

| Model | Normal | Congested | Rapid | Congested ÷ Normal |
|---|---|---|---|---|
| Last value | 2.70 | 6.60 | 9.03 | 2.4× |
| Historical avg. | 2.90 | 11.98 | 10.18 | 4.1× |
| No graph | 2.27 | 6.17 | 7.72 | 2.7× |
| Fixed graph (DCRNN) | 2.12 | 5.28 | 6.40 | 2.5× |
| Graph attention | 2.07 | 5.07 | 6.13 | 2.4× |

## MAE by regime — 60min, labelled by regime at prediction time (observed hour)

| Model | Normal | Congested | Rapid | Congested ÷ Normal |
|---|---|---|---|---|
| Last value | 3.91 | 13.63 | 12.35 | 3.5× |
| Historical avg. | 3.16 | 10.82 | 8.34 | 3.4× |
| No graph | 3.41 | 10.65 | 9.20 | 3.1× |
| Fixed graph (DCRNN) | 2.84 | 8.35 | 7.22 | 2.9× |
| Graph attention | 2.78 | 7.99 | 6.93 | 2.9× |

## MAE by regime — 15min, labelled by regime of the true future speed

| Model | Normal | Congested | Rapid | Congested ÷ Normal |
|---|---|---|---|---|
| Last value | 2.43 | 4.61 | 24.83 | 1.9× |
| Historical avg. | 2.79 | 12.93 | 14.09 | 4.6× |
| No graph | 1.96 | 4.82 | 22.05 | 2.5× |
| Fixed graph (DCRNN) | 1.92 | 4.57 | 15.66 | 2.4× |
| Graph attention | 1.90 | 4.48 | 14.39 | 2.4× |

## MAE by regime — 60min, labelled by regime of the true future speed

| Model | Normal | Congested | Rapid | Congested ÷ Normal |
|---|---|---|---|---|
| Last value | 2.73 | 5.37 | 29.52 | 2.0× |
| Historical avg. | 2.64 | 11.91 | 12.21 | 4.5× |
| No graph | 2.24 | 7.72 | 22.13 | 3.4× |
| Fixed graph (DCRNN) | 2.14 | 7.36 | 14.29 | 3.4× |
| Graph attention | 2.13 | 7.01 | 13.54 | 3.3× |

## Difference vs fixed graph (MAE, input labelling, 95% CI; negative = better than fixed)

| Model | Horizon | Normal | Congested | Rapid |
|---|---|---|---|---|
| Last value | 15min | +0.58 [+0.57, +0.60] * | +1.32 [+1.21, +1.45] * | +2.63 [+2.54, +2.72] * |
| Last value | 60min | +1.07 [+1.00, +1.16] * | +5.29 [+4.55, +6.11] * | +5.13 [+4.85, +5.42] * |
| Historical avg. | 15min | +0.78 [+0.72, +0.85] * | +6.70 [+6.16, +7.24] * | +3.78 [+3.49, +4.08] * |
| Historical avg. | 60min | +0.33 [+0.29, +0.37] * | +2.47 [+2.12, +2.82] * | +1.12 [+0.91, +1.34] * |
| No graph | 15min | +0.15 [+0.14, +0.17] * | +0.89 [+0.78, +1.03] * | +1.32 [+1.24, +1.41] * |
| No graph | 60min | +0.57 [+0.50, +0.66] * | +2.30 [+1.98, +2.61] * | +1.98 [+1.82, +2.15] * |
| Graph attention | 15min | -0.04 [-0.05, -0.04] * | -0.20 [-0.25, -0.16] * | -0.27 [-0.32, -0.23] * |
| Graph attention | 60min | -0.06 [-0.08, -0.04] * | -0.36 [-0.52, -0.22] * | -0.29 [-0.40, -0.19] * |

\* = 95% interval excludes zero.
