# Evaluation protocol and provenance

[Study design](experiments.md) · [Evidence by page](report_mapping.md) · [Run instructions](reproduction.md)

## What was fixed before test

Only one comparison was confirmatory. Study 03 uses the PRKAN CE model at 5% exceptions, with six versus one extra training colors per digit. For every seed from 0 to 9, subtract the K = 1 probe accuracy from the K = 6 accuracy. Use the final epoch-20 checkpoint throughout.

The 102-model release covers 9 baseline, 18 additional quantity, 57 additional diversity and 18 weighted models. Studies 05–07 and 09 are validation-only. Study 10 was conceived after the official evaluation and is explicitly post hoc.

| Evidence | Scope |
|---|---|
| [Frozen notebook snapshot](provenance/frozen_08.ipynb.json) | Original pre-test notebook 08 stored as JSON for inspection |
| [Release record](../result/08_evaluation/full/core_release.json) | Source revision, SHA-256 digests of the frozen notebook and 102 checkpoints, planned contrast and scope |
| [Official execution](../result/08_evaluation/full/official_execution.ipynb.json) | Historical outputs. The sole code change from the frozen snapshot was enabling `OPEN_TEST`. |
| [Test manifest](../result/08_evaluation/full/test/manifest.json) | Exact IDs and four study numbers used in the official evaluation |
| [Validation manifest](../result/08_evaluation/full/validation/manifest.json) | 171 IDs across studies 01–07 |
| [Study 10 manifest](../result/10_unseen_hues/full/validation/manifest.json) | Validation IDs by model, 30 weight hashes, reference prediction hashes, view order, device and software |

The source experiment was frozen at revision `4ece9c17f6ea5adaf3ac9f93ffa3cc7d66198734`. This independent release uses the results and working code at `b1791a9a418da98388a1e84b6d9a91066d023577`. Previous revision IDs and paths in the historical JSON refer to the original project. The working [notebook 08](../notebooks/08_evaluation.ipynb) defaults to validation and limits official evaluation to the original four studies.

The executed test ran on December 16, 2026 Eastern, which falls on December 17 in the UTC record. The original run log estimated 4½ minutes including Drive transfers and summaries. This wall-clock estimate cannot be inferred from predictions. The 18 weighted checkpoints were regenerated and validated before the release. The earlier 171-run review remains the validation reference. In the release record, `validation_reference_sha256` identifies that CSV. The separate `validation_all_runs_sha256` describes the smaller 102-run rehearsal.

## How we score a model

For each digit and offset, calculate the fraction of that digit's images labeled correctly. Report percentages throughout. The official test has unequal digit counts, so cell means and image means can differ.

| Metric | Calculation |
|---|---|
| Probe | Equal-weight mean of the 30 digit–offset cells at offsets 7–9 |
| Aligned / shared alternative | Equal-weight mean at offset 0 / offset 1 |
| All colors | Equal-weight mean of all 100 cells |
| Worst probe | Minimum over 30 cells within a model, then average over seeds |
| Flip | Disagreement with the same image at offset 0, averaged over the 30 probe cells |
| All ten | Fraction of images with all ten predictions correct, weighting each image equally |
| Owner error | Incorrect probe prediction equal to the digit that owns the displayed color |
| Owner share | Compute owner errors divided by total errors per seed, then average |

The two K = 9 baseline controls have seen all pairs. The paper uses all-color accuracy for those comparisons. Study 10 compares every original hue with a complete set of rotated hues. Its average covers ten views per image and differs from the reserved three-offset probe.

## Pairing and inference

Use unrounded seed-level differences, sample SD and a two-sided 95% Student t interval with `n−1` degrees of freedom. The seed is the unit of replication. Recolorings share handwriting. These intervals describe seed variation on a single split. Three-seed contrasts, weighting interactions, geometry and architecture comparisons are exploratory.

Each probe color has two nearest distinct RGB neighbors. Count each neighbor the digit saw during training, including the aligned color. For transition groups, average the relevant cells within each contributing seed first and then average those seed means. The example in Figure 4 is the first test zero in file order that was correct at offset 0 and incorrect on a probe for the 5%, K = 6, seed-0 PRKAN.

## Post-test follow-up

The Colab mount failed for study 10. A temporary transfer notebook supplied the verified validation subset and original weights to an L4. The same scoring and aggregation code generated the five archived outputs. All 1,200,000 original predictions matched before the new hues were scored. The transfer notebook and raw weights are excluded. The standalone [notebook 10](../notebooks/10_unseen_hues.ipynb) reads the originals from Drive or checks a fresh training run against its own predictions.
