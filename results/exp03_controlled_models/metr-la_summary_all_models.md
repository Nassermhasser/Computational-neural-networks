# Results summary (metr-la test set)

Seeds per model: Last value 1, Historical avg. 1, No graph 3, Fixed graph (DCRNN) 3, Graph attention 3, Full attention 1, Learned graph 1

## Share of test data per regime

| Labelling | Normal | Congested | Rapid |
|---|---|---|---|
| input | 84.5% | 8.6% | 6.9% |
| outcome | 85.5% | 8.7% | 5.8% |

## Overall accuracy (all regimes), mean±std over seeds

| Model | 15 min MAE | 30 min MAE | 60 min MAE | 60 min RMSE |
|---|---|---|---|---|
| Last value | 3.50 | 4.21 | 5.39 | 10.31 |
| Historical avg. | 4.19 | 4.19 | 4.19 | 7.85 |
| No graph | 3.01±0.00 | 3.62±0.00 | 4.49±0.00 | 9.04 |
| Fixed graph (DCRNN) | 2.71±0.00 | 3.15±0.00 | 3.69±0.01 | 7.67 |
| Graph attention | 2.64±0.01 | 3.08±0.02 | 3.61±0.03 | 7.56 |
| Full attention | 2.65 | 3.06 | 3.52 | 7.38 |
| Learned graph | 2.80 | 3.21 | 3.64 | 7.69 |

## MAE by regime — 15min, labelled by regime at prediction time (observed hour)

| Model | Normal | Congested | Rapid | Congested ÷ Normal |
|---|---|---|---|---|
| Last value | 2.70 | 6.60 | 9.03 | 2.4× |
| Historical avg. | 2.90 | 11.98 | 10.18 | 4.1× |
| No graph | 2.27±0.00 | 6.18±0.01 | 7.73±0.01 | 2.7× |
| Fixed graph (DCRNN) | 2.12±0.00 | 5.28±0.01 | 6.41±0.02 | 2.5× |
| Graph attention | 2.08±0.01 | 5.08±0.01 | 6.15±0.02 | 2.4× |
| Full attention | 2.07 | 5.18 | 6.18 | 2.5× |
| Learned graph | 2.15 | 5.70 | 6.91 | 2.7× |

## MAE by regime — 30min, labelled by regime at prediction time (observed hour)

| Model | Normal | Congested | Rapid | Congested ÷ Normal |
|---|---|---|---|---|
| Last value | 3.14 | 9.14 | 10.57 | 2.9× |
| Historical avg. | 3.00 | 11.55 | 9.46 | 3.9× |
| No graph | 2.69±0.00 | 8.30±0.01 | 8.67±0.01 | 3.1× |
| Fixed graph (DCRNN) | 2.41±0.00 | 6.79±0.01 | 7.00±0.01 | 2.8× |
| Graph attention | 2.38±0.01 | 6.57±0.06 | 6.77±0.06 | 2.8× |
| Full attention | 2.35 | 6.58 | 6.73 | 2.8× |
| Learned graph | 2.43 | 7.14 | 7.32 | 2.9× |

## MAE by regime — 60min, labelled by regime at prediction time (observed hour)

| Model | Normal | Congested | Rapid | Congested ÷ Normal |
|---|---|---|---|---|
| Last value | 3.91 | 13.63 | 12.35 | 3.5× |
| Historical avg. | 3.16 | 10.82 | 8.34 | 3.4× |
| No graph | 3.41±0.00 | 10.65±0.03 | 9.21±0.00 | 3.1× |
| Fixed graph (DCRNN) | 2.85±0.01 | 8.33±0.06 | 7.23±0.02 | 2.9× |
| Graph attention | 2.80±0.02 | 8.05±0.05 | 6.99±0.07 | 2.9× |
| Full attention | 2.73 | 7.84 | 6.82 | 2.9× |
| Learned graph | 2.79 | 8.31 | 7.15 | 3.0× |

## MAE by regime — 60min, labelled by regime of the true future speed

| Model | Normal | Congested | Rapid | Congested ÷ Normal |
|---|---|---|---|---|
| Last value | 2.73 | 5.37 | 29.52 | 2.0× |
| Historical avg. | 2.64 | 11.91 | 12.21 | 4.5× |
| No graph | 2.25±0.00 | 7.77±0.07 | 22.06±0.10 | 3.5× |
| Fixed graph (DCRNN) | 2.15±0.01 | 7.25±0.10 | 14.39±0.11 | 3.4× |
| Graph attention | 2.15±0.02 | 7.20±0.19 | 13.54±0.09 | 3.4× |
| Full attention | 2.10 | 6.91 | 13.22 | 3.3× |
| Learned graph | 2.10 | 7.20 | 14.24 | 3.4× |

## Relative MAE reduction vs fixed graph (%), input labelling, mean±std over seed pairs

| Model | Horizon | All | Normal | Congested | Rapid |
|---|---|---|---|---|---|
| No graph | 15min | -10.9±0.2 | -7.1±0.2 | -17.0±0.2 | -20.6±0.3 |
| No graph | 30min | -15.1±0.1 | -11.4±0.2 | -22.2±0.4 | -23.9±0.1 |
| No graph | 60min | -21.6±0.3 | -19.6±0.5 | -27.8±1.2 | -27.4±0.4 |
| Graph attention | 15min | +2.5±0.2 | +1.8±0.3 | +3.8±0.1 | +4.1±0.3 |
| Graph attention | 30min | +2.2±0.5 | +1.4±0.3 | +3.3±1.0 | +3.3±0.7 |
| Graph attention | 60min | +2.3±0.5 | +1.8±0.3 | +3.4±1.0 | +3.3±0.7 |
| Full attention | 15min | +2.4 | +2.3 | +1.9 | +3.4 |
| Full attention | 30min | +2.8 | +2.6 | +3.4 | +3.7 |
| Full attention | 60min | +4.3 | +3.7 | +6.1 | +5.5 |
| Learned graph | 15min | -3.5 | -1.4 | -8.1 | -8.0 |
| Learned graph | 30min | -2.1 | -0.8 | -4.9 | -4.7 |
| Learned graph | 60min | +1.2 | +1.6 | +0.4 | +1.0 |

## Relative MAE reduction vs fixed graph (%), outcome labelling, mean±std over seed pairs

| Model | Horizon | All | Normal | Congested | Rapid |
|---|---|---|---|---|---|
| No graph | 15min | -10.9±0.2 | -2.0±0.1 | -5.2±0.2 | -40.9±0.4 |
| No graph | 30min | -15.1±0.1 | -2.5±0.3 | -4.9±1.4 | -46.4±0.7 |
| No graph | 60min | -21.6±0.3 | -4.5±0.5 | -7.2±2.2 | -53.3±1.9 |
| Graph attention | 15min | +2.5±0.2 | +0.8±0.2 | +1.4±0.4 | +8.1±0.5 |
| Graph attention | 30min | +2.2±0.5 | +0.1±0.4 | +0.6±2.4 | +6.7±0.5 |
| Graph attention | 60min | +2.3±0.5 | +0.1±0.6 | +0.7±3.8 | +5.9±0.6 |
| Full attention | 15min | +2.4 | +1.6 | +2.0 | +5.0 |
| Full attention | 30min | +2.8 | +1.5 | +3.6 | +5.2 |
| Full attention | 60min | +4.3 | +1.7 | +6.2 | +7.5 |
| Learned graph | 15min | -3.5 | +1.6 | -3.9 | -18.4 |
| Learned graph | 30min | -2.1 | +1.7 | -2.3 | -9.5 |
| Learned graph | 60min | +1.2 | +1.6 | +2.2 | +0.3 |

## Share of total absolute error by regime (60 min, input labelling)

| Model | Normal (data / error) | Congested (data / error) | Rapid (data / error) | Congested+rapid error |
|---|---|---|---|---|
| Last value | 84.4% / 61.8% | 8.6% / 22.0% | 7.0% / 16.2% | 38.2% |
| Historical avg. | 84.4% / 63.8% | 8.6% / 22.2% | 7.0% / 13.9% | 36.2% |
| No graph | 84.4% / 64.8% | 8.6% / 20.7% | 7.0% / 14.5% | 35.2% |
| Fixed graph (DCRNN) | 84.4% / 66.3% | 8.6% / 19.8% | 7.0% / 13.9% | 33.7% |
| Graph attention | 84.4% / 66.7% | 8.6% / 19.6% | 7.0% / 13.8% | 33.3% |
| Full attention | 84.4% / 66.7% | 8.6% / 19.5% | 7.0% / 13.8% | 33.3% |
| Learned graph | 84.4% / 66.0% | 8.6% / 20.0% | 7.0% / 14.0% | 34.0% |

## Difference vs fixed graph (MAE, input labelling, seed-averaged, 95% block-bootstrap CI)

Negative = better than fixed. \* = interval excludes zero.

| Model | Horizon | Normal | Congested | Rapid |
|---|---|---|---|---|
| Last value | 15min | +0.58 [+0.57, +0.60] * | +1.32 [+1.21, +1.44] * | +2.62 [+2.53, +2.71] * |
| Last value | 30min | +0.73 [+0.69, +0.76] * | +2.35 [+2.04, +2.67] * | +3.57 [+3.43, +3.72] * |
| Last value | 60min | +1.06 [+0.98, +1.14] * | +5.30 [+4.55, +6.12] * | +5.12 [+4.84, +5.40] * |
| Historical avg. | 15min | +0.78 [+0.72, +0.85] * | +6.70 [+6.17, +7.24] * | +3.77 [+3.48, +4.06] * |
| Historical avg. | 30min | +0.59 [+0.54, +0.64] * | +4.76 [+4.32, +5.17] * | +2.46 [+2.20, +2.72] * |
| Historical avg. | 60min | +0.32 [+0.27, +0.36] * | +2.48 [+2.13, +2.84] * | +1.11 [+0.91, +1.34] * |
| No graph | 15min | +0.15 [+0.14, +0.16] * | +0.90 [+0.79, +1.03] * | +1.32 [+1.24, +1.40] * |
| No graph | 30min | +0.28 [+0.25, +0.31] * | +1.51 [+1.30, +1.72] * | +1.67 [+1.55, +1.80] * |
| No graph | 60min | +0.56 [+0.49, +0.64] * | +2.31 [+2.01, +2.63] * | +1.98 [+1.82, +2.14] * |
| Graph attention | 15min | -0.04 [-0.04, -0.03] * | -0.20 [-0.23, -0.17] * | -0.26 [-0.30, -0.22] * |
| Graph attention | 30min | -0.03 [-0.04, -0.03] * | -0.22 [-0.29, -0.16] * | -0.23 [-0.29, -0.17] * |
| Graph attention | 60min | -0.05 [-0.07, -0.04] * | -0.28 [-0.40, -0.17] * | -0.24 [-0.31, -0.16] * |
| Full attention | 15min | -0.05 [-0.06, -0.04] * | -0.10 [-0.14, -0.06] * | -0.23 [-0.27, -0.19] * |
| Full attention | 30min | -0.07 [-0.08, -0.06] * | -0.21 [-0.29, -0.13] * | -0.27 [-0.33, -0.20] * |
| Full attention | 60min | -0.12 [-0.14, -0.10] * | -0.50 [-0.64, -0.36] * | -0.40 [-0.50, -0.31] * |
| Learned graph | 15min | +0.03 [+0.02, +0.04] * | +0.43 [+0.36, +0.50] * | +0.50 [+0.43, +0.57] * |
| Learned graph | 30min | +0.02 [+0.00, +0.03] * | +0.35 [+0.25, +0.45] * | +0.32 [+0.23, +0.42] * |
| Learned graph | 60min | -0.06 [-0.08, -0.04] * | -0.02 [-0.16, +0.12] | -0.08 [-0.18, +0.02] |
