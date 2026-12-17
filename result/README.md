# Saved experimental evidence

[Paper](../report/report.pdf) · [Reproduce](../docs/reproduction.md) · [Evaluation protocol](../docs/evaluation_protocol.md)

This directory mirrors the full-run outputs from `MyDrive/DL_Project3/result/`. The [SHA-256 manifest](SHA256SUMS) covers 1,597 original files. Smoke tests and empty placeholders are omitted. The published sample is **211 distinct training runs or stages**, including 40 placement models. Evaluation in 08 and 10 reuses trained models.

| Study | Validation | Official test | Distinct fits stored here |
|---|---|---|---:|
| 01 · Alignment | [Summary](01_baselines/full/validation/summary.csv) | [Summary](01_baselines/full/test/summary.csv) | 9 |
| 02 · Quantity | [Sweep](02_quantity/full/validation/runs.csv) | [Sweep](02_quantity/full/test/runs.csv) | 18 |
| 03 · Diversity | [Pairs](03_diversity/full/validation/primary_pairs.csv) | [Pairs](03_diversity/full/test/primary_pairs.csv) · [Errors](03_diversity/full/test/probe_error_summary.csv) | 57 |
| 04 · Weighting | [Models](04_weighting/full/validation/runs.csv) | [Contrasts](04_weighting/full/test/paired.csv) | 18 |
| 05 · GRPO | [Contrasts](05_grpo/full/validation/paired.csv) | — | 30 |
| 06 · Routing | [Diagnostics](06_uncertainty/full/validation/confidence_summary.csv) | — | 12 |
| 07 · Architecture | [Models](07_architectures/full/validation/runs.csv) | — | 27 |
| 08 · Evaluation | [171 scores](08_evaluation/full/validation/all_runs.csv) | [102 scores](08_evaluation/full/test/all_runs.csv) | 0 |
| 09 · Placement | [Scores](09_placement/full/validation/placement_scores.csv) · [Contrasts](09_placement/full/validation/placement_paired.csv) | — | 40 |
| 10 · Unseen hues | [Summary](10_unseen_hues/full/validation/summary.csv) · [Contrasts](10_unseen_hues/full/validation/paired.csv) | — | 0 |

## Anatomy of a run

For example, [p5_k6_prkan_ce_s0](03_diversity/full/p5_k6_prkan_ce_s0/) is the 5% exception, six-alternative PRKAN with ordinary cross-entropy at seed 0. Reused controls stay with the study that first trained them. K = 1 controls for seeds 0–2 reside under 02, and the seven additional controls for seeds 3–9 live under 03.

| File | Contents |
|---|---|
| `config.json` | Dataset digest, split, method, seed and training hyperparameters |
| `runtime.json` | Software, GPU, parameter count, update count and RGB palette |
| `pair_counts.csv` | Training counts with digit rows and palette-index columns |
| `history.csv` | Each epoch's timing, training statistics and available validation checkpoints. Blank intermediate measurements mean the metric was not sampled. |
| `done.json` / `test.json` | Final validation / official test metrics |
| `validation.npz` / `test.npz` | Predictions in offset order, truth, probability gap, per-cell accuracies and palette |
| Selected PNG files | Learning curves, confusion across colors and illustrative failure cases |

The 211 validation arrays have 4,000 images each. The 102 test arrays have 10,000 each. Prediction axes are `[offset, image]`. The `by_digit_offset` field is indexed by digit, then relative color offset. Use `numpy.load(path, allow_pickle=False)`.

## Study 10

[The combined file](10_unseen_hues/full/validation/predictions.npz) has predictions shaped `[30, 22, 4000]`, plus `truth`, `ids`, `colors` and `run_ids`. Read the [manifest](10_unseen_hues/full/validation/manifest.json) for the exact order. The 10 original offsets are followed by 10 midpoint hues, a sum-matched gray and a norm-matched gray. There are 2,640,000 predictions in total. The first 1,200,000 replay the original views.
