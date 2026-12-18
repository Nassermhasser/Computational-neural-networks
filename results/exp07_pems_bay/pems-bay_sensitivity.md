# Threshold sensitivity (pems-bay, 60min, input labelling)

Default thresholds: congested_frac 0.6, rapid_mph 10.

## No graph: relative MAE reduction vs fixed graph (%)

| Congested frac | Rapid mph | Share congested | Share rapid | Normal | Congested | Rapid | Hard ÷ normal |
|---|---|---|---|---|---|---|---|
| 0.5 | 7.5 | 3.1% | 3.5% | -9.4 | -18.1 | -15.9 | nan× |
| 0.5 | 10 | 3.3% | 2.4% | -9.5 | -17.9 | -16.9 | nan× |
| 0.5 | 15 | 3.5% | 1.2% | -9.7 | -17.9 | -17.9 | nan× |
| 0.6 | 7.5 | 4.1% | 3.5% | -9.1 | -17.9 | -15.9 | nan× |
| 0.6 | 10 | 4.4% | 2.4% | -9.3 | -17.7 | -16.9 | nan× |
| 0.6 | 15 | 4.7% | 1.2% | -9.4 | -17.7 | -17.9 | nan× |
| 0.7 | 7.5 | 5.0% | 3.5% | -8.8 | -18.0 | -15.9 | nan× |
| 0.7 | 10 | 5.5% | 2.4% | -8.9 | -17.7 | -16.9 | nan× |
| 0.7 | 15 | 6.0% | 1.2% | -9.0 | -17.7 | -17.9 | nan× |

## Graph attention: relative MAE reduction vs fixed graph (%)

| Congested frac | Rapid mph | Share congested | Share rapid | Normal | Congested | Rapid | Hard ÷ normal |
|---|---|---|---|---|---|---|---|
| 0.5 | 7.5 | 3.1% | 3.5% | +1.2 | +1.1 | -0.3 | 0.3× |
| 0.5 | 10 | 3.3% | 2.4% | +1.2 | +1.1 | -0.6 | 0.2× |
| 0.5 | 15 | 3.5% | 1.2% | +1.1 | +0.9 | -0.4 | 0.2× |
| 0.6 | 7.5 | 4.1% | 3.5% | +1.3 | +0.7 | -0.3 | 0.1× |
| 0.6 | 10 | 4.4% | 2.4% | +1.3 | +0.6 | -0.6 | -0.0× |
| 0.6 | 15 | 4.7% | 1.2% | +1.2 | +0.4 | -0.4 | 0.0× |
| 0.7 | 7.5 | 5.0% | 3.5% | +1.4 | +0.4 | -0.3 | 0.0× |
| 0.7 | 10 | 5.5% | 2.4% | +1.4 | +0.4 | -0.6 | -0.1× |
| 0.7 | 15 | 6.0% | 1.2% | +1.3 | +0.2 | -0.4 | -0.1× |
