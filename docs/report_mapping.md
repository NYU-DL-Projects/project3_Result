# Where each result comes from

[IEEE paper, US Letter](../report.pdf) · [Study designs](experiments.md) · [Evaluation protocol](evaluation_protocol.md) · [Rebuild instructions](reproduction.md)

Use `python report/verify_results.py` to audit the frozen evidence. [evidence.py](../report/evidence.py) reads raw predictions, training counts, runtime metadata and histories. [make_tables.py](../report/make_tables.py) converts those measurements into LaTeX rows. [verify_results.py](../report/verify_results.py) checks the reported statistics and the archived plotting inputs. [make_figures.py](../report/make_figures.py) draws the figures from the checked data.

## Figures

| Paper | Output | Inputs and calculation |
|---|---|---|
| p. 2 · Fig. 1 | [Training assignments](../report/figures/design.pdf) | Digit 0 in seed 0. [K = 1](../result/02_quantity/full/p5_k1_prkan_ce_s0/pair_counts.csv), [K = 3](../result/03_diversity/full/p5_k3_prkan_ce_s0/pair_counts.csv), [K = 6](../result/03_diversity/full/p5_k6_prkan_ce_s0/pair_counts.csv) and the [seed palette](../result/03_diversity/full/p5_k6_prkan_ce_s0/runtime.json). |
| p. 2 · Fig. 2 | [Quantity](../report/figures/quantity.pdf) | [02 test runs](../result/02_quantity/full/test/runs.csv). Mean and sample SD over seeds 0–2 of `shared_alt` and `probe` at each rate. |
| p. 3 · Fig. 3 | [Diversity](../report/figures/diversity.pdf) | [03 test grid](../result/03_diversity/full/test/runs.csv) and [paired differences](../result/03_diversity/full/test/primary_pairs.csv). Six positive rates on the left, ten differences at 5% on the right. |
| p. 4 · Fig. 4 | [Failure image](../report/figures/failure_examples.png) and [error analysis](../report/figures/errors.pdf) | [Seed-0 test predictions](../result/03_diversity/full/p5_k6_prkan_ce_s0/test.npz), first row of the [saved failures](../result/03_diversity/full/p5_k6_prkan_ce_s0/test_failures.png), [error categories](../result/03_diversity/full/test/probe_error_summary.csv) and [neighbor transitions](../result/03_diversity/full/test/neighbor_transitions.csv). Index 13 is a zero predicted as nine at offset 9. |
| p. 5 · Fig. 5 | [Placement](../report/figures/placement.pdf) | [Seed-10 ordered palette](../result/09_placement/full/p5_ring111111_prkan_ce_s10/validation.npz) and [paired effects](../result/09_placement/full/validation/placement_paired.csv) at offsets 7–9. |
| p. 5 · Fig. 6 | [Learning curves](../report/figures/learning.pdf) | [04 validation run IDs](../result/04_weighting/full/validation/runs.csv) locate the six `history.csv` files for p = 5%, K = 6. Average epochs 1, 5, 10, 15, 20 across seeds per loss. |

## Tables

| Paper | Generated rows | Source |
|---|---|---|
| p. 2 · Table I | [Baselines](../report/tables/01_baselines.tex) | 01 aligned and all-color means on [validation](../result/01_baselines/full/validation/runs.csv) and [test](../result/01_baselines/full/test/runs.csv), plus [all-ten rates](../result/08_evaluation/full/test/all_ten_summary.csv). |
| p. 3 · Table II | [Diversity](../report/tables/02_diversity.tex) | [102 official rows](../result/08_evaluation/full/test/all_runs.csv). Select 5% PRKAN CE for each K, seeds 0–9. Take the worst cell within each individual run. |
| p. 4 · Table III | [Placement](../report/tables/03_placement.tex) | [40 models](../result/09_placement/full/validation/placement_scores.csv). Per-arm counts and accuracy at each held-out offset. The 0.005% mean is displayed as <0.01%. |
| p. 4 · Table IV | [Weighting](../report/tables/04_weighting.tex) | [04 official runs](../result/04_weighting/full/test/runs.csv) and [contrasts](../result/04_weighting/full/test/paired.csv). Compare the same three seeds for each rate and K. |
| p. 5 · Table V | [Architecture](../report/tables/05_architecture.tex) | [07 validation runs](../result/07_architectures/full/validation/runs.csv). Read parameter counts from each run's `runtime.json` and compute K = 6 minus 1 within seed. |
| p. 6 · Table VI | [New hues](../report/tables/06_hues.tex) | [Combined predictions](../result/10_unseen_hues/full/validation/predictions.npz), [per-run metrics](../result/10_unseen_hues/full/validation/runs.csv) and [paired intervals](../result/10_unseen_hues/full/validation/paired.csv). |

**Rounding.** Subtract unrounded scores within seed. Round displayed table entries to two decimals, with exact ties rounded away from zero. For the CNN at K = 3, 7,692 + 8,017 + 7,520 correct views out of 36,000 give exactly 64.525%. Table V therefore displays 64.53%. The earlier PDF displayed 64.52%. The underlying run files and all estimated gains are unchanged.

## Additional numerical claims

| Pages | Check in `verify_results.py` | Data and interpretation |
|---|---|---|
| 1–3 | `quantities` | Compare empirical conditional entropy with the analytic formula. Recompute baseline and quantity contrasts, the ten paired gains, and 5% K = 6 versus 20% K = 1 on three shared validation seeds. [02 validation](../result/02_quantity/full/validation/runs.csv) · [03 validation](../result/03_diversity/full/validation/runs.csv) |
| 3–4 | `colors` | Recompute error shares, adjacent cells, transition groups and [sole-neighbor effects](../result/03_diversity/full/test/sole_neighbor.csv) from each test palette and prediction array. |
| 4–6 | `placement` | Check the distances to training colors at offsets 7 and 8 in A and B. Match A–D by seeds 10–19 and check all 12 contrasts, including the center's five positive and five negative changes. |
| 4–5 | `weighting` | Recompute all 18 paired gains, aligned-accuracy trade-offs, the weighting interaction, epoch-5 to epoch-20 changes and model rankings. |
| 5 | `policy` | Recompute all four [GRPO comparisons](../result/05_grpo/full/validation/paired.csv) against the corresponding supervised controls. Check reward ties and [routing](../result/06_uncertainty/full/validation/runs.csv) from the epoch logs. |
| 5–6 | `transfer` | Check all seven transfer measures, seed intervals and the two gray gains. |
| 6 | `timing` | Sum `elapsed_s` over the 102 core histories and separately over all 211 histories. Divide the full total by 3,600 for L4 GPU-hours. |

The [bibliography](../report/references.bib) identifies the sources of published comparisons on pages 1 and 2. The [protocol](evaluation_protocol.md) records the approximate original test-session duration. Citations, human contributions and wall-clock estimates are historical information outside the statistical reconstruction.
