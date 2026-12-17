# Learning Shape or Interpolating Color?

**Counterexample diversity and placement on Colored MNIST**

Hongda Wu · Jingyu He · NYU Deep Learning · Fall 2026

**[Read the six-page IEEE paper](report.pdf)** · [Find the evidence for each figure and table](docs/report_mapping.md) · [Reproduce the results](docs/reproduction.md) · [Browse the data](result/) · [GitHub](https://github.com/NYU-DL-Projects/project3_Result.git)

![A handwritten zero classified as zero in nine colors and nine in the last color. Each label shows the color offset and prediction.](assets/failure_example.png)

*The handwriting never changes. At the last color, the classifier reads this zero as a nine.* [Test image 13, seed 0](result/03_diversity/full/p5_k6_prkan_ce_s0/test_failures.png)

## How should we spend 2,400 counterexamples?

Color alone predicts the training label 95% of the time. We give the same 2,400 exceptions among 48,000 images **one, three or six extra colors per digit**. We then test on three digit–color combinations per digit that all three conditions withheld.

**Six alternatives beat one by 38.81 percentage points** on the official MNIST test. Every paired seed improved. The 95% paired Student t interval is 36.03 to 41.59 points. Even at six alternatives, fewer than half of test images were recognized correctly in every color.

| Extra colors per digit | Held-out accuracy ± seed SD | Prediction changed | Correct in all ten colors |
|---:|---:|---:|---:|
| 1 | 31.59% ± 7.92% | 68.33% | 0.10% |
| 3 | 51.94% ± 11.34% | 47.90% | 10.55% |
| 6 | **70.40% ± 9.95%** | **29.34%** | **43.21%** |

![Held-out accuracy by rate and diversity, and the ten paired gains at a fixed 5% exception budget.](assets/main_results.png)

[Ten seed pairs](result/03_diversity/full/test/primary_pairs.csv) · [All 102 test scores](result/08_evaluation/full/test/all_runs.csv) · [Evaluation protocol](docs/evaluation_protocol.md)

## Verify the paper on a laptop

Use Python 3.12 from the repository root. The audit reads the included predictions and logs. Once the packages are installed it works offline, without Colab, model weights or a dataset download.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python report/verify_results.py
```

To rebuild the six tables, six figures and paper, install a full TeX Live distribution and run `make reproduce`. The build updates `report.pdf` at the repository root. The paper uses the two-column IEEE conference format on US Letter paper. See the [step-by-step guide](docs/reproduction.md) for Python-only checks, protocol tests, exact inputs and fresh training.

## What else did we learn?

![At fixed 95% alignment, 240 exceptions for digit zero are split over one, three or six colors.](assets/experiment_design.png)

- **Quantity and diversity.** On three matched validation seeds, 2,400 exceptions spread over six alternatives reached 68.43%. Four times as many exceptions concentrated in one alternative reached 38.01%.
- **Location.** Moving one alternative next to an unseen color improved accuracy there by 57.84 points on validation. Spreading distant examples with the nearby examples fixed changed center accuracy by just +0.68 points (95% interval −1.49 to +2.86).
- **Loss and model choice.** Weighting improved all 18 paired test comparisons. On validation, all four architectures benefited from diversity. The CNN reached 87.14% at six alternatives.
- **Reward-based training.** Most groups of eight predictions received identical rewards. GRPO added at most 1.09 points on average over its matched supervised control.
- **Entirely new hues.** After the test, we evaluated 30 frozen models on validation. Rotating the palette by 18° gave ten new hues. Accuracy rose from 43.61% to 81.70%, but only 44.71% of images passed every new hue. The new hues measure interpolation.

## Experiments

[Study designs and settings](docs/experiments.md) · [Training order and Drive layout](docs/reproduction.md#fresh-training-on-colab)

| Notebook | Question or comparison | Paper page | Run |
|---|---|---:|---|
| [01 · Baseline controls](notebooks/01_baselines.ipynb) | Perfect, 99% and independent colors | 2 | [Open in Colab ↗](https://colab.research.google.com/github/NYU-DL-Projects/project3_Result/blob/main/notebooks/01_baselines.ipynb) |
| [02 · Quantity](notebooks/02_quantity.ipynb) | How many exceptions help with one alternative? | 2–3 | [Open in Colab ↗](https://colab.research.google.com/github/NYU-DL-Projects/project3_Result/blob/main/notebooks/02_quantity.ipynb) |
| [03 · Diversity](notebooks/03_diversity.ipynb) | How much does spreading the same exceptions help? | 2–4 | [Open in Colab ↗](https://colab.research.google.com/github/NYU-DL-Projects/project3_Result/blob/main/notebooks/03_diversity.ipynb) |
| [04 · Weighted loss](notebooks/04_weighting.ipynb) | What changes if exceptions carry half the loss? | 4–5 | [Open in Colab ↗](https://colab.research.google.com/github/NYU-DL-Projects/project3_Result/blob/main/notebooks/04_weighting.ipynb) |
| [05 · GRPO](notebooks/05_grpo.ipynb) | Does reward-based fine-tuning improve on supervised updates? | 5 | [Open in Colab ↗](https://colab.research.google.com/github/NYU-DL-Projects/project3_Result/blob/main/notebooks/05_grpo.ipynb) |
| [06 · Routing](notebooks/06_uncertainty.ipynb) | Does sending uncertain cases to GRPO help? | 5 | [Open in Colab ↗](https://colab.research.google.com/github/NYU-DL-Projects/project3_Result/blob/main/notebooks/06_uncertainty.ipynb) |
| [07 · Architectures](notebooks/07_architectures.ipynb) | Does the gain transfer to MLP, CNN and ViT? | 5 | [Open in Colab ↗](https://colab.research.google.com/github/NYU-DL-Projects/project3_Result/blob/main/notebooks/07_architectures.ipynb) |
| [08 · Evaluation](notebooks/08_evaluation.ipynb) | Which models were evaluated on the official test? | 1–5 | [Open in Colab ↗](https://colab.research.google.com/github/NYU-DL-Projects/project3_Result/blob/main/notebooks/08_evaluation.ipynb) |
| [09 · Placement](notebooks/09_placement.ipynb) | Does spreading distant hues help if nearby examples stay fixed? | 4–5 | [Open in Colab ↗](https://colab.research.google.com/github/NYU-DL-Projects/project3_Result/blob/main/notebooks/09_placement.ipynb) |
| [10 · New hues and gray](notebooks/10_unseen_hues.ipynb) | Does the effect extend to colors missing from training? | 5–6 | [Open in Colab ↗](https://colab.research.google.com/github/NYU-DL-Projects/project3_Result/blob/main/notebooks/10_unseen_hues.ipynb) |

Each notebook is self-contained. Use a Colab L4 or A100 for training. The checked-in working copy of 08 defaults to validation. Studies 05–07, 09 and 10 use validation only. The archived test is complete.

## Repository guide

| Path | Contents |
|---|---|
| [report.pdf](report.pdf) | Complete paper, including figures, tables and references |
| [report/](report/) | LaTeX, BibTeX, generated rows, figures and offline analysis |
| [notebooks/](notebooks/) | Ten Colab notebooks, [shared code](notebooks/study.py), [builder](notebooks/build_notebooks.py) and [tests](notebooks/verify.py) |
| [result/](result/) | Full-run predictions, histories, per-seed measurements and release records |
| [docs/](docs/) | Design, protocol, reproduction instructions and evidence by report page |
| [assets/](assets/) | README previews rendered from the paper and its figures |

## Authors and acknowledgments

Hongda Wu built the pipeline, ran studies 01–03 and performed the official evaluation. Jingyu He proposed the topic, ran 04–07 and led validation, error analysis and the placement study.

The project adapts the [PRKAN attention implementation](https://github.com/hoangthangta/All-KAN/blob/main/models/prkan.py) to RGB input. The [bibliography](report/references.bib) credits the data, methods and prior work. OpenAI Codex assisted with implementation, experiment execution, verification, figures, writing and repository preparation. Claude contributed to placement and error analysis. Gemini reviewed that code.
