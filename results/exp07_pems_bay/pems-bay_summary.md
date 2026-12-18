# Results summary (pems-bay test set)

Seeds per model: Last value 1, Historical avg. 1, No graph 1, Fixed graph (DCRNN) 1, Graph attention 1

## Share of test data per regime

| Labelling | Normal | Congested | Rapid |
|---|---|---|---|
| input | 93.2% | 4.4% | 2.4% |
| outcome | 93.2% | 4.1% | 2.7% |

## Overall accuracy (all regimes), mean±std over seeds

| Model | 15 min MAE | 30 min MAE | 60 min MAE | 60 min RMSE |
|---|---|---|---|---|
| Last value | 1.59 | 2.17 | 3.04 | 6.99 |
| Historical avg. | 2.63 | 2.63 | 2.63 | 5.23 |
| No graph | 1.41 | 1.87 | 2.43 | 5.62 |
| Fixed graph (DCRNN) | 1.34 | 1.74 | 2.19 | 5.10 |
| Graph attention | 1.34 | 1.74 | 2.17 | 5.06 |

## MAE by regime — 15min, labelled by regime at prediction time (observed hour)

| Model | Normal | Congested | Rapid | Congested ÷ Normal |
|---|---|---|---|---|
| Last value | 1.29 | 4.83 | 7.64 | 3.8× |
| Historical avg. | 2.09 | 10.19 | 9.82 | 4.9× |
| No graph | 1.16 | 4.45 | 5.43 | 3.8× |
| Fixed graph (DCRNN) | 1.12 | 3.97 | 5.01 | 3.5× |
| Graph attention | 1.12 | 4.04 | 5.07 | 3.6× |

## MAE by regime — 30min, labelled by regime at prediction time (observed hour)

| Model | Normal | Congested | Rapid | Congested ÷ Normal |
|---|---|---|---|---|
| Last value | 1.68 | 8.34 | 10.06 | 5.0× |
| Historical avg. | 2.14 | 9.84 | 8.55 | 4.6× |
| No graph | 1.50 | 6.92 | 7.16 | 4.6× |
| Fixed graph (DCRNN) | 1.42 | 5.98 | 6.41 | 4.2× |
| Graph attention | 1.42 | 5.98 | 6.50 | 4.2× |

## MAE by regime — 60min, labelled by regime at prediction time (observed hour)

| Model | Normal | Congested | Rapid | Congested ÷ Normal |
|---|---|---|---|---|
| Last value | 2.28 | 14.30 | 12.46 | 6.3× |
| Historical avg. | 2.21 | 9.11 | 7.00 | 4.1× |
| No graph | 1.99 | 8.90 | 7.83 | 4.5× |
| Fixed graph (DCRNN) | 1.82 | 7.56 | 6.70 | 4.2× |
| Graph attention | 1.80 | 7.52 | 6.74 | 4.2× |

## MAE by regime — 60min, labelled by regime of the true future speed

| Model | Normal | Congested | Rapid | Congested ÷ Normal |
|---|---|---|---|---|
| Last value | 1.70 | 4.84 | 27.41 | 2.8× |
| Historical avg. | 2.00 | 10.26 | 9.42 | 5.1× |
| No graph | 1.45 | 7.00 | 17.92 | 4.8× |
| Fixed graph (DCRNN) | 1.37 | 6.31 | 14.93 | 4.6× |
| Graph attention | 1.35 | 5.88 | 15.07 | 4.3× |

## Relative MAE reduction vs fixed graph (%), input labelling, mean±std over seed pairs

| Model | Horizon | All | Normal | Congested | Rapid |
|---|---|---|---|---|---|
| No graph | 15min | -5.0 | -3.4 | -12.0 | -8.3 |
| No graph | 30min | -7.7 | -5.6 | -15.7 | -11.7 |
| No graph | 60min | -11.1 | -9.3 | -17.7 | -16.9 |
| Graph attention | 15min | -0.2 | +0.2 | -1.9 | -1.1 |
| Graph attention | 30min | +0.2 | +0.4 | -0.0 | -1.4 |
| Graph attention | 60min | +1.1 | +1.3 | +0.6 | -0.6 |

## Relative MAE reduction vs fixed graph (%), outcome labelling, mean±std over seed pairs

| Model | Horizon | All | Normal | Congested | Rapid |
|---|---|---|---|---|---|
| No graph | 15min | -5.0 | -2.8 | -5.7 | -16.4 |
| No graph | 30min | -7.7 | -3.9 | -5.4 | -19.2 |
| No graph | 60min | -11.1 | -6.0 | -10.9 | -20.0 |
| Graph attention | 15min | -0.2 | +0.5 | -4.5 | -0.2 |
| Graph attention | 30min | +0.2 | +0.8 | -1.9 | -0.5 |
| Graph attention | 60min | +1.1 | +1.2 | +6.8 | -1.0 |

## Share of total absolute error by regime (60 min, input labelling)

| Model | Normal (data / error) | Congested (data / error) | Rapid (data / error) | Congested+rapid error |
|---|---|---|---|---|
| Last value | 93.2% / 69.7% | 4.4% / 20.7% | 2.4% / 9.7% | 30.3% |
| Historical avg. | 93.2% / 78.5% | 4.4% / 15.2% | 2.4% / 6.3% | 21.5% |
| No graph | 93.2% / 76.3% | 4.4% / 16.1% | 2.4% / 7.6% | 23.7% |
| Fixed graph (DCRNN) | 93.2% / 77.6% | 4.4% / 15.2% | 2.4% / 7.2% | 22.4% |
| Graph attention | 93.2% / 77.4% | 4.4% / 15.3% | 2.4% / 7.3% | 22.6% |

## Difference vs fixed graph (MAE, input labelling, seed-averaged, 95% block-bootstrap CI)

Negative = better than fixed. \* = interval excludes zero.

| Model | Horizon | Normal | Congested | Rapid |
|---|---|---|---|---|
| Last value | 15min | +0.16 [+0.16, +0.17] * | +0.87 [+0.75, +0.98] * | +2.63 [+2.45, +2.78] * |
| Last value | 30min | +0.26 [+0.25, +0.28] * | +2.36 [+1.99, +2.72] * | +3.65 [+3.38, +3.89] * |
| Last value | 60min | +0.45 [+0.42, +0.49] * | +6.74 [+5.76, +7.68] * | +5.76 [+5.37, +6.13] * |
| Historical avg. | 15min | +0.97 [+0.91, +1.04] * | +6.23 [+5.88, +6.64] * | +4.81 [+4.54, +5.08] * |
| Historical avg. | 30min | +0.72 [+0.66, +0.79] * | +3.86 [+3.58, +4.18] * | +2.14 [+1.90, +2.37] * |
| Historical avg. | 60min | +0.39 [+0.33, +0.46] * | +1.54 [+1.26, +1.87] * | +0.30 [+0.12, +0.49] * |
| No graph | 15min | +0.04 [+0.04, +0.04] * | +0.48 [+0.43, +0.53] * | +0.42 [+0.39, +0.45] * |
| No graph | 30min | +0.08 [+0.07, +0.09] * | +0.94 [+0.82, +1.06] * | +0.75 [+0.69, +0.82] * |
| No graph | 60min | +0.17 [+0.15, +0.19] * | +1.34 [+1.16, +1.52] * | +1.13 [+1.02, +1.26] * |
| Graph attention | 15min | -0.00 [-0.00, -0.00] * | +0.07 [+0.05, +0.09] * | +0.06 [+0.03, +0.08] * |
| Graph attention | 30min | -0.01 [-0.01, -0.00] * | +0.00 [-0.05, +0.05] | +0.09 [+0.04, +0.13] * |
| Graph attention | 60min | -0.02 [-0.03, -0.02] * | -0.05 [-0.16, +0.06] | +0.04 [-0.03, +0.12] |
