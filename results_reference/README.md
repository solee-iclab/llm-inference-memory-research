# Reference measured results

All `summary.csv`, `paired_reductions.csv`, `paired_performance.csv`, and `status.json` files were copied unchanged from the original runs where available. Per-trial tables were exported with dataset text, generated text/token IDs and private diagnostic fields removed (see `provenance.json` for exact removed columns). Values and order of retained columns/rows are unchanged. CSV encoding may differ from the original. Original archives are not included; preserve them privately.

The run statuses are intentionally retained, including OOM warm-up failures and the skipped forced-backend condition. `results_reference/` is not a destination for new runs. New run output is ignored by Git when using the default local workspace.
