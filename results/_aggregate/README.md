# Aggregated results (original output of the evaluation pipeline)

One folder per dataset, holding every model. The `expXX_*` folders contain the subset of these files
for each experiment. Model keys: `last_value`, `hist_avg`, `none` (no graph), `fixed` (DCRNN road graph),
`gat` (graph attention over road neighbors), `attn` (full attention over all sensors), `adaptive` (learned static graph).
Labelling: `input` = regime from the observed hour, `outcome` = regime from the true future speeds.
