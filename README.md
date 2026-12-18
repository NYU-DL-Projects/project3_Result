# Learning Shape or Interpolating Color?

**Counterexample diversity and placement on Colored MNIST**

Hongda Wu ([@soraber](https://github.com/soraber)) · Jingyu He ([@Sorry-Monkey](https://github.com/Sorry-Monkey)) · NYU Deep Learning · Fall 2026

**[Read the six-page IEEE paper](report.pdf)** · [Verify the results](#verify-the-paper-on-a-laptop) · [Find each figure and table](docs/report_mapping.md) · [Browse the data](result/) · [Run in Colab](#experiments)

![A handwritten zero classified as zero in nine colors and nine in the last color. Each label shows the color offset and prediction.](assets/failure_example.png)

*The classifier reads this zero correctly in nine colors. In yellow-green, it predicts a nine. That gives this image 90% accuracy across colors, but it fails the all-ten test.* [Figure 4 in the paper](report.pdf) · [Test image 13, seed 0](result/03_diversity/full/p5_k6_prkan_ce_s0/test_failures.png)

## How should we spend 2,400 counterexamples?

Each digit has a dominant color in 95% of its training images. We recolor the same 2,400 exceptions among 48,000 images, giving each digit **one, three or six extra colors**. We train a PRKAN classifier from scratch in each condition and evaluate it on the same 30 digit–color pairs withheld from training.

**Held-out accuracy rose from 31.59% to 70.40%** on the official MNIST test. All ten paired seeds improved, with a mean gain of **38.81 percentage points** (95% paired *t* interval 36.03–41.59). Even with six extra colors, the model recognized only **43.21%** of test images in every color.

| Extra colors per digit | Held-out accuracy ± seed SD | Flip rate | Correct in all ten colors |
|---:|---:|---:|---:|
| 1 | 31.59% ± 7.92% | 68.33% | 0.10% |
| 3 | 51.94% ± 11.34% | 47.90% | 10.55% |
| 6 | **70.40% ± 9.95%** | **29.34%** | **43.21%** |

Held-out accuracy gives each of the 30 pairs equal weight. The flip rate measures how often a held-out color changes the prediction relative to the digit’s dominant color. The last column counts an image only if all ten predictions are correct.

![Held-out accuracy by rate and diversity, and the ten paired gains at a fixed 5% exception budget.](assets/main_results.png)

[Ten seed pairs](result/03_diversity/full/test/primary_pairs.csv) · [All 102 test scores](result/08_evaluation/full/test/all_runs.csv) · [Evaluation protocol](docs/evaluation_protocol.md)

## Verify the paper on a laptop

The verifier recomputes the paper’s statistics from saved predictions and training logs. It runs offline after setup, without a GPU, model weights or an MNIST download.

Clone the repository, or skip this step if you are already in its root folder.

```sh
git clone https://github.com/NYU-DL-Projects/project3_Result.git
cd project3_Result
```

Use Python 3.12. On macOS or Linux, run

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python report/verify_results.py
```

The verifier checks 1,597 archived files and all six tables. Look for the following line in its output.

```text
Official paired gain: +38.81 pp [36.03, 41.59]
```

To rebuild the six tables, six figures and paper, install a full TeX Live distribution and run `make reproduce`. The build updates `report.pdf` at the repository root. The paper uses the two-column IEEE conference format on US Letter paper. See the [step-by-step guide](docs/reproduction.md) for Python-only checks, protocol tests, exact inputs and fresh training.

## What else did we learn?

![At fixed 95% alignment, 240 exceptions for digit zero are split over one, three or six colors.](assets/experiment_design.png)

- **Quantity and diversity.** On three matched validation seeds, 2,400 exceptions spread over six alternatives reached 68.43%. Four times as many exceptions concentrated in one alternative reached 38.01%.
- **Color placement.** Moving the extra color from offset 1 to 6 raised validation accuracy at offset 7 by 57.84 points. At the center (offset 8), the nearest training color stayed two steps away, but the model now saw a color that close on each side. Accuracy there rose 17.28 points. [Spreading only the distant examples](result/09_placement/full/validation/placement_paired.csv) changed center accuracy by +0.68 points (95% interval −1.49 to +2.86).
- **Loss and model choice.** Weighting improved all 18 paired test comparisons. On validation, all four architectures benefited from diversity. The CNN reached 87.14% at six alternatives.
- **Reward-based training.** At 1% and 5% counterexamples, [GRPO](result/05_grpo/full/validation/paired.csv) trailed ordinary cross-entropy by 2.26 and 0.28 points on validation. Weighted GRPO improved on weighted cross-entropy by 1.09 and 0.88 points, respectively. Each comparison used three paired seeds.
- **Entirely new hues.** After the test, we evaluated 30 frozen models on validation. Rotating the palette by 18° gave ten new hues. Accuracy rose from 43.61% to 81.70%, but only 44.71% of images passed every new hue. The new hues measure interpolation.

## Experiments

[Study designs and settings](docs/experiments.md) · [Training order and Drive layout](docs/reproduction.md#fresh-training-on-colab)

Training and validation across 211 distinct runs or stages (3,632 epochs) took **0.72 L4 GPU-hours**. The logs exclude setup, file transfers, reruns, idle time and separate evaluations in 08 and 10.

For a fresh run, choose a Colab L4 or A100 and a separate Drive workspace. Start with notebook 01 in `MODE = 'smoke'` to check the setup. Training notebooks download MNIST once and reuse compatible checkpoints under `MyDrive/DL_Project3/`.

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
| [09 · Placement](notebooks/09_placement.ipynb) | Does spreading distant hues help if nearby examples stay fixed? | 4–6 | [Open in Colab ↗](https://colab.research.google.com/github/NYU-DL-Projects/project3_Result/blob/main/notebooks/09_placement.ipynb) |
| [10 · New hues and gray](notebooks/10_unseen_hues.ipynb) | Does the effect extend to colors missing from training? | 5–6 | [Open in Colab ↗](https://colab.research.google.com/github/NYU-DL-Projects/project3_Result/blob/main/notebooks/10_unseen_hues.ipynb) |

**Evaluation prerequisites**

- **08** defaults to validation. Complete 01–04 for the core review or 01–07 for the 171-run review. The [official test results](result/08_evaluation/full/test/all_runs.csv) are already included. Keep `OPEN_TEST = False` when reviewing validation.
- **10** reuses 30 full-run checkpoints from 02–03. Set `RETRAINED = True` for independently trained models. The default checks the original release hashes. To verify Table VI without checkpoints, use the [offline verifier](#verify-the-paper-on-a-laptop).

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
