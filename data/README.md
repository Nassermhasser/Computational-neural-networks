# Data

Both datasets are the public benchmarks released with DCRNN (Li et al., ICLR 2018).
They are **not** committed to this repository because of their size.

| Dataset | Sensors | Period | Interval | Files |
|---|---|---|---|---|
| METR-LA | 207 loop detectors, Los Angeles County highways | Mar–Jun 2012 | 5 min | `metr-la.h5`, `adj_mx.pkl`, `graph_sensor_locations.csv` |
| PEMS-BAY | 325 sensors, San Francisco Bay Area | 6 months of 2017 | 5 min | `pems-bay.h5`, `adj_mx_bay.pkl`, `graph_sensor_locations_bay.csv` |

## How to get them

Put these files in `data/raw/` (the training notebook downloads them automatically):

| File | Source |
|---|---|
| `metr-la.h5` | DCRNN release, mirrored at https://github.com/deepkashiwa20/MegaCRN (`METRLA/metr-la.h5`) |
| `pems-bay.h5` | DCRNN release on Zenodo: https://zenodo.org/records/4263971 |
| `adj_mx.pkl`, `adj_mx_bay.pkl` | https://github.com/liyaguang/DCRNN (`data/sensor_graph/`) |
| `graph_sensor_locations.csv`, `graph_sensor_locations_bay.csv` | same folder (used for the attention distance analysis) |

Then run the scripts with `--data_dir data/raw`.

## Processed data

`src/data.py` builds the windows in memory (chronological 70/10/20 split, 12 input steps → 12 output steps,
missing readings stored as 0 and masked), so nothing needs to be saved here; the folder is kept for cached arrays.
