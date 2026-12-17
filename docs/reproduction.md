# Reproducing the study

[Paper](../report.pdf) · [Results](../result/) · [Evidence by page](report_mapping.md) · [Protocol](evaluation_protocol.md)

Choose a workflow by the question you want to answer.

| Goal | What you need | Entry point |
|---|---|---|
| Recompute published statistics | Python 3.12 and four packages | `python report/verify_results.py` |
| Rebuild the six tables and six figures | Same environment | `make tables figures` |
| Build the six-page IEEE PDF from included assets | Full TeX Live, latexmk and BibTeX | `make paper` |
| Check notebook logic and saved controls | Additional local testing packages | `make protocol` |
| Train independent models | Colab L4 or A100 and a fresh Google Drive workspace | [Training order](#fresh-training-on-colab) |

## 1. Offline verification

Start in the repository root. Python 3.12.3 was used for the offline checks.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python report/verify_results.py
```

The last command works without network access, PyTorch, Drive or downloaded MNIST. It validates 1,597 archived files, the frozen evaluation code, 211 training histories, predictions for 102 official models, the 40 placement runs included in the 211, and the separate 30-model transfer export. It reads the generated table bodies and checks them against fresh calculations. Keep Python assertions enabled.

| Check | Expected value |
|---|---:|
| Official K = 6 minus K = 1 | +38.81 pp [36.03, 41.59] |
| 5% K = 6 minus 20% K = 1, validation seeds 0–2 | +30.4 pp |
| D minus C at the center | +0.68 pp [−1.49, 2.86] |
| B minus A at offset 7 | +57.84 pp [53.22, 62.46] |
| Largest average GRPO gain versus matched CE | +1.09 pp |
| Gain on ten midpoint hues | +38.09 pp [36.23, 39.96] |

The verifier is specific to the frozen archive. It checks the exact data hashes before recomputing metrics. Keep independent reruns separate. Runtime observations and prior-work comparisons have distinct sources in the [evidence map](report_mapping.md).

## 2. Generate the figures, tables and paper

```sh
make reproduce
```

This regenerates the tables and figures, runs verification, and updates the [root PDF](../report.pdf) after a successful build. LaTeX uses `report/build/` for intermediate files. For systems without Make, the equivalent commands are

```sh
python report/make_tables.py
python report/make_figures.py
python report/verify_results.py
cd report
latexmk -pdf -outdir=build -halt-on-error -interaction=nonstopmode report.tex
cp build/report.pdf ../report.pdf
```

Run `python report/make_tables.py --check` to compare the table rows without changing any files. The rows live in [report/tables](../report/tables/). Figure 4 checks the failure case and reuses the saved image panel from the original execution. Its error and adjacency plots are generated from the verified statistics.

The paper uses the IEEEtran conference class, 10-point type, US Letter paper and two columns. Install pdfLaTeX, BibTeX, IEEEtran (class and bibliography style), cite, balance, amsmath, amssymb, graphicx, booktabs, array, xcolor, microtype and hyperref. The [source](../report/report.tex) includes all eight numbered sections. Statistics are checked by section, independent of where a figure floats. The archive already includes the figures and table bodies, so `make paper` also works without Python. Optional `make assets` uses Poppler's `pdftoppm` to regenerate the README previews from the distributed paper and figures. Different font and TeX versions can affect binary output and line breaks.

## 3. Optional notebook tests

```sh
python -m pip install -r notebooks/requirements.txt
python notebooks/verify.py
```

The local suite tests settings, split and assignment logic, synthetic examples, saved palettes and counts, matched controls, routing diagnostics, placement and notebook 10's summary code. All notebooks run in preview mode in these tests. No training or real model inference runs on the laptop.

[study.py](../notebooks/study.py) contains the shared implementation. [build_notebooks.py](../notebooks/build_notebooks.py) generates the standalone 01–09 notebooks and skips those with recorded executions. For code changes, regenerate from a copy with cleared outputs. Notebook 10 is maintained separately. The optional test dependency pins describe the local environment. Colab uses its preinstalled GPU stack.

## Fresh training on Colab

1. Open a notebook from the [index](../README.md#experiments) or upload its `.ipynb` file through Colab's File menu. Select a single NVIDIA L4 or A100. Use `PREVIEW_ONLY = True` for a plan without Drive access. Set it back to `False` for execution.
2. Use a fresh Drive workspace. All notebooks use `MyDrive/DL_Project3/`. An existing working folder may contain saved checkpoints, so use a separate Drive or change that project folder name consistently in every notebook used for an independent rerun. Avoid overlapping writers.
3. Set `MODE = 'smoke'` in a training notebook to check the workflow, then change to `MODE = 'full'` and run all cells again. Smoke and full outputs are separate. `MAX_NEW_RUNS = 1` times a single pending run. Use `None` to complete the plan. Existing compatible full runs are reused.
4. Run **01 → 02 → 03 → 04** for the core, followed by **05 → 06 → 07** for the validation extensions. The first training notebook downloads MNIST, verifies its SHA-256 digest, and saves `data/mnist.npz` and `data/split_181.npz`. Later runs reuse those files.
5. In **08**, use `STUDY_IDS = (1, 2, 3, 4, 5, 6, 7)` with `OPEN_TEST = False` to reproduce the 171-run validation summary. Run **09** in full mode with `ARMS = 'CDAB'` for all 40 placement models. A core-only validation review in 08 writes into the same validation directory. Preserve the 171-run version if doing both.
6. To score a **new, frozen reproduction** on the test split, run **08** once with `MODE = 'full'`, `STUDY_IDS = (1, 2, 3, 4)` and `OPEN_TEST = True`. Restore the switch to `False` afterward. The published test is already complete. Use the saved files for all further comparisons.
7. Run **10** with `RETRAINED = True` after training full 02–03 on a fresh Drive. This checks each new checkpoint against its own validation predictions and writes to `10_unseen_hues/full/retrained_validation/`. The default `False` requires the exact original weights and split and writes to `full/validation/`. This notebook has no training mode.
8. Save the new Drive results separately. Compare means and paired differences with the archived results. A new training run can differ across GPU, software versions and random operations. The original weights and optimizer states are excluded from this release.

The original evaluation used NVIDIA L4, Python 3.13.18, PyTorch 2.14.1+cu130 and CUDA 13.0. [Example runtime](../result/03_diversity/full/p5_k6_prkan_ce_s0/runtime.json) · [Per-study costs and settings](experiments.md)
