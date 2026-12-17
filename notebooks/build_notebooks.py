"""Rebuild the self-contained Colab notebooks using only Python's standard library."""
import argparse
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
SOURCE = (HERE/'study.py').read_text()
sections = re.split(r'^# %% (\w+)\s*$',SOURCE,flags=re.MULTILINE)
blocks = dict(zip(sections[1::2],sections[2::2]))
# Each notebook embeds the relevant source so a single upload to Colab is sufficient.
topics = [
('01_baselines','Can a classifier use color as a shortcut?',
"""Compare perfect alignment, 99% alignment with all nine alternatives, and independent colors.
At 99% alignment each digit has 48 counterexamples spread across nine colors. Counts differ by at most one.
The independent control uses ten equally frequent colors per digit. Use **all-colors accuracy** for the three-way comparison.
Only the fully aligned model has never seen offsets 7–9. In the other two arms these are familiar pairs.

The goal is a qualitative check of [Nam et al., Tables 1–3](https://proceedings.neurips.cc/paper_files/paper/2020/file/eddc3427c5d77843c2253f1e799fe933-Paper.pdf). The split, architecture and palette differ from that paper.""",
"""Compare all-colors accuracy for independent and 99%-aligned training. Check that high aligned accuracy can coexist with low accuracy after recoloring. Report both measurements even if the gap is small."""),
('02_quantity','How many counterexamples help at fixed diversity?',
"""Change only the percentage of counterexamples. Every positive rate uses one extra color per digit.
The grid is **0, 0.5, 1, 2, 5, 10 and 20%**. The zero anchor has no extra colors.
At higher rates the same counterexamples remain in the set. Sample count, initialization, palette and minibatch order stay paired within seed.""",
"""Plot probe accuracy and flip rate together with the shared alternative (+1). A high +1 score with flat performance on +7 through +9 suggests specialization. Report each change relative to 0% and avoid declaring a threshold after inspecting test results."""),
('03_diversity','Can diverse counterexamples replace more examples?',
"""Cross six positive rates with **K = 1, 3 and 6** alternative colors per digit. The primary comparison fixes the budget at 5%.
All K values use the same counterexample image IDs per seed and rate. Only their color assignment changes.
At 5% this redistributes 240 examples per digit into groups of 240, 80 or 40. The three probe pairings stay unseen.
Full mode uses **seeds 0–9 at 5%** for every K and seeds 0–2 at the other rates.
From 75 runs it reuses 18 completed K = 1 controls from 02. The 57 new runs include seven extra K = 1 controls stored in 03.
Smoke mode still checks just the three K values with seed 0.

The broader question builds on [Uselis et al., ICML 2025](https://proceedings.mlr.press/v267/uselis25a.html).
Here the model predicts only the digit and the dominant color remains frequent.""",
"""Report K6 minus K1 at 5% first. Then compare 1% K6 with 5% and 10% K1. Check whether the spread over seeds exceeds the paired effects. Discuss the trade-off between coverage and examples per pairing."""),
('04_weighting','Does giving more weight to rare examples reduce shortcut reliance?',
"""Compare cross-entropy with a weighted version from the same initialization at **1% and 5%**, each with K = 1, 3 and 6.
For a conflict fraction f, the per-image multipliers are 0.5/f for conflicting and 0.5/(1−f) for aligned images.
The mean weight is one. Both arms see each example once per epoch. The weighted arm uses known color assignments from the generator.""",
"""Report paired changes in probe and aligned accuracy in percentage points. Inspect the loss of the rare group for signs of memorization at 1%. Explain the extra supervision used to construct the weights."""),
('05_grpo','Does reward-based fine-tuning add value beyond weighting?',
"""**Optional.** At 1% and 5% with K = 6, train one supervised checkpoint per seed and rate. Branch into plain CE, weighted CE, GRPO and weighted GRPO.
Sample eight categorical digit guesses per image with binary correctness rewards. Collect up to four minibatches under a fixed policy, then optimize a clipped objective with exact KL to the frozen model.
Weight the per-image objective after reward normalization. Scaling rewards before standardization would largely cancel.

This adapts [GRPO](https://arxiv.org/abs/2402.03300) to a single decision. [DAPO §3.2](https://arxiv.org/abs/2503.14476) discusses groups with no reward variation.""",
"""Compare RL minus CE at each weighting level. The arms match optimizer updates, while costs differ. Report the percentage of groups with equal rewards and total training time. Equal rewards remove the policy advantage, but KL can still contribute."""),
('06_uncertainty','Does routing uncertain training cases to GRPO help?',
"""**Optional.** Repeat the paired 1% and 5% K = 6 setting with four weighted branches.
The frozen six-epoch classifier chooses the training route once. If its highest two probabilities differ by at most **0.10**, use the GRPO loss. Otherwise use CE.
The random control matches the number of routed images separately for aligned and conflicting examples.
Both methods compute rollouts for the entire batch, then select losses. This isolates the effect of routing quality at matched rollout cost.

The validation subset is defined separately using the same frozen classifier on evaluation views. None of those views enter the training gate. The idea relates to [Sun et al., NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/fd54731cc635e2ed6033e8a0e193eddf-Abstract-Conference.html).""",
"""Compare the gap rule with random routing, weighted CE and weighted GRPO on the entire probe set first. Then inspect close_probe and close_views. If few examples qualify, report that limitation. A zero routing rate makes the gate equivalent to weighted CE."""),
('07_architectures','How much does model architecture change the diversity effect?',
"""**Optional.** Use 5% counterexamples and K = 1, 3 and 6. Compare RGB PRKAN, a three-hidden-layer MLP, a small two-convolution CNN and a four-block ViT with 7×7 patches.
Train from scratch for an equal number of updates. Parameter counts and training time are logged.
These classic model families are optional comparisons to the 2025 PRKAN variant.""",
"""Report parameter counts, runtime, probe accuracy and flip rate. A shared optimizer makes this a fixed-recipe comparison. Avoid generalizing to each architecture's best tuned performance."""),
('08_evaluation','Review validation results and evaluate frozen checkpoints',
"""**Evaluation only.** Select the studies below. The default selection covers all core comparisons.
First leave OPEN_TEST disabled and inspect the validation tables. Confirm that all requested full runs have finished before opening the official test.
The core plan contains 102 unique full runs. Study 03 uses seeds 0–9 at 5% and seeds 0–2 for cross-rate comparisons.
Re-running with OPEN_TEST enabled reuses completed test predictions. The scripts never optimize on these images.""",
"""Use paired.csv to report changes in percentage points with per-seed values and sample standard deviations. Use the completed study figures to write the report. The official test images must stay out of training, hyperparameter search and method selection."""),
('09_placement','Does spreading distant counterexamples help when nearby colors stay fixed?',
"""**Exploratory, validation only.** Arrange the ten palette colors in hue order, so neighboring palette indices are neighboring hues. Offsets 7–9 then form one unseen arc between offset 6 and the aligned color. Seeds 10–19 rotate the ring and reverse it for odd seeds.
At 5%, every arm keeps 4,560 aligned images and the same 240 counterexamples per digit. Only their offsets change. **A** puts all 240 at +1 and **B** all at +6. **C** puts 40 each at +1, +5 and +6 and 120 at +3. **D** puts 40 at each offset from +1 to +6.
C and D give identical images to offsets 0, 1, 5 and 6, the training colors within three ring steps of offset 8. The primary comparison is D minus C at offset 8.
Runs use protocol version v2 and live in 09_placement. Notebook 08 refuses them, so the official test never scores them. Set ARMS = 'CD' to train only the 20 matched runs if time is short.""",
"""Report D minus C at offset 8 over ten paired seeds, then each probe offset, the overall probe, aligned accuracy, flip and all-ten success. B minus A and D minus B show whether placement at the edge of the arc matters. A positive D minus C shows that distant assignments can help at the center despite identical nearby examples for that digit. Other digits still share each color, and the ring replaces the random palette order used in 01–07."""),
]

def make_cell(kind,text):
    source = text.strip()+'\n'
    cid = hashlib.sha256(source.encode()).hexdigest()[:12]
    cell = dict(cell_type=kind, id=cid, metadata={}, source=source.splitlines(True))
    if kind=='code':
        cell.update(outputs=[],execution_count=None)
    return cell


def md(text):
    return make_cell('markdown',text)


def code(text):
    return make_cell('code',text)


def pieces(block, *boundaries, policy=True):
    src = blocks[block].strip()
    if block == 'training':
        # Drop only explicitly marked policy sections for supervised experiments.
        tag = r'^[ ]*# begin policy\n(.*?)^[ ]*# end policy\n'
        src, count = re.subn(tag, r'\1' if policy else '', src, flags=re.DOTALL|re.MULTILINE)
        assert count == 5 and '# end policy' not in src
    markers = [0]+[src.index(term) for term in boundaries]+[len(src)]
    return [code(src[a:b]) for a,b in zip(markers,markers[1:])]


def analyses(i):
    if i not in (3, 6, 8, 9):
        return []
    cells = [md("""## 7. Additional analyses of saved predictions
These checks use the current split and the same final checkpoints. The primary comparison stays fixed.
No extra training is needed. Each error bar shows one sample standard deviation across seeds when available."""),
             *pieces('predictions'),
             code("""if not PREVIEW_ONLY and READY:
    VIEWS = read_views(ROOT, MODE, RUNS, SPLIT)""")]
    if i in (3, 8):
        cells += [md("""### How to read the primary comparison
Study 03 saves primary_pairs.csv and primary_pairs.png beside paired.csv. At 5%, subtract K = 1 probe accuracy from K = 6 for each of the ten seeds. The two-sided 95% Student t interval uses the sample SD of these paired differences divided by the square root of the number of seeds. It describes seed variability for this fixed handwriting split. Single-seed smoke checks omit the interval. Cross-rate comparisons pair only seeds 0–2.

### How close are the held-out colors to a training color?
For each digit and probe color, measure the smallest Euclidean RGB distance to any color used for that digit, including its primary color. An adjacent pair has a training color at the nearest possible nonzero distance on the palette ring.

Compare K = 3 and K = 6 against K = 1 on the **same pairs**. Group them by whether they already had a neighbor at K = 1. Average paired changes within each seed first. The groups can have different sizes. This exploratory comparison cannot establish the causal effect of distance alone.

In study 03's split folder, color_distance_pairs.csv contains each distance and accuracy. The runs, paired and summary tables contain coverage, within-seed changes and across-seed estimates."""),
                  *pieces('distance', 'def distance_report('),
                  code("""if not PREVIEW_ONLY and READY and 3 in PLANS:
    distance_report({r: VIEWS[r] for r in PLANS[3]}, ROOT/'result'/STUDIES[2]/MODE/SPLIT, SPLIT)""")]
    if i in (6, 8):
        cells += [md("""### Which confidently wrong predictions are corrected?
Use only the three probe recolorings of each evaluation image. Call a wrong prediction confident when its top-two probability gap is at least 0.90. This descriptive threshold does not change the training gate of 0.10. A large gap need not imply well-calibrated probabilities.

The first rate divides each model's confident errors by all probe views. The second divides corrections by the **same warm-up model's confident errors** for every branch at a given rate and seed. A smaller gap without a correct answer earns no credit. Blank rates have a zero denominator. Counts refer to views and seeds provide the replicates.

Study 06 saves confidence_runs.csv, confidence_summary.csv and confidence.png per split. Also check the shares of all errors at gaps ≤ 0.10 and ≥ 0.90."""),
                  *pieces('confidence', 'def confidence_report('),
                  code("""if not PREVIEW_ONLY and READY and 6 in PLANS:
    confidence_report({r: VIEWS[r] for r in PLANS[6]}, ROOT/'result'/STUDIES[5]/MODE/SPLIT, SPLIT)""")]
    if i == 8:
        cells += [md("""### Which wrong digit, and how close was a training color?
Classify every probe view at offsets 7–9 as correct, as the **owner** of the displayed color (the digit whose aligned color it is) or as another digit. An owner answer is consistent with following color, but handwriting alone could produce it. Rates weight each digit–offset cell equally, so unequal test digit counts do not change the weighting.

Each palette color has two nearest RGB neighbors on the ring. For every probe cell, count how many of them the digit saw in training, including its aligned color, and track how that count changes from K = 1 to K = 3 or 6 on the same handwriting and palette. Cells that keep the **same single** seen neighbor are split by whether it is the aligned color, whose 4,560 images never change, or the alternative at +1. Average cells within seed first.

Study 03's split folder receives probe_error_cells.csv, probe_error_runs.csv, probe_error_summary.csv, neighbor_transitions.csv, sole_neighbor.csv and probe_errors.png. This analysis is descriptive and was specified before the official test."""),
                  *pieces('errors', 'def error_report('),
                  code("""if not PREVIEW_ONLY and READY and 3 in PLANS:
    error_report({r: VIEWS[r] for r in PLANS[3]}, ROOT/'result'/STUDIES[2]/MODE/SPLIT, SPLIT)""")]
    if i == 9:
        cells += [md("""### Accuracy across the unseen arc
For each arm, average digit accuracy at offsets 7, 8 and 9. Within three ring steps of offset 8, the training offsets 0, +1, +5 and +6 receive identical images in C and D. The offsets that differ are at least four steps away: four from +2 and +4, five from +3. Pair arms within seed and report mean, sample SD and a two-sided 95% Student t interval. The all-ten score counts handwriting classified correctly in every color.

The split folder receives placement_scores.csv, placement_paired.csv and placement.png. The test split is refused."""),
                  *pieces('placement'),
                  code("""if not PREVIEW_ONLY and READY:
    placement_report(recorded(ROOT,MODE,RUNS,SPLIT), VIEWS, ROOT/'result'/STUDIES[8]/MODE/SPLIT, SPLIT)""")]
    if i == 8:
        cells += [md("""### Which handwriting samples survive every recoloring?
An image passes only if **all ten predictions equal the true digit**. A consistently wrong prediction fails. Each image gets one vote in all_ten. The original all_colors metric weights each digit–color cell equally and averages accuracy across views.

Each point in all_ten.png is a model, method, rate and K combination averaged over seeds. Use all_runs.csv for image counts and per-run percentages and all_ten_summary.csv for means and seed spread."""),
                  *pieces('all_ten')]
    return cells


def build(i,slug,title,opening,closing):
    evaluate = i==8
    intro = """Open this file in **Google Colab** and select **L4 or A100**. All code is included.
Allow the Google Drive mount. The working directory is **MyDrive/DL_Project3/**.
Use the first code cell for settings. PREVIEW_ONLY prints the plan without mounting Drive, training or saving anything."""
    if not evaluate:
        intro += """

Run once with MODE = "smoke" to check the pipeline. For formal results set MODE = "full" and run all cells again.
The notebook computes missing controls and resumes completed work from Drive. Avoid simultaneous writers to a shared run."""
    options = """MODE = 'full'
STUDY_IDS = (1, 2, 3, 4)  # Add 5, 6 or 7 only if you finished the optional comparisons.
OPEN_TEST = False  # Switch on only after freezing all decisions.""" if evaluate else f"""MODE = 'smoke'   # 'smoke' for one short GPU check, 'full' for the study
STUDY_IDS = ({i},)  # Fixed for this training notebook.
MAX_NEW_RUNS = None  # Set to 1 to time the first pending run before a sweep."""
    if evaluate:
        options += "\nassert STUDY_IDS and all(1 <= s <= 7 for s in STUDY_IDS), 'Study 09 is validation-only.'"
    else:
        options += f"\nassert STUDY_IDS == ({i},), 'Open the corresponding notebook to run a different study.'"
    if evaluate:
        options += "\nif OPEN_TEST and tuple(STUDY_IDS) != (1, 2, 3, 4):\n    raise ValueError('Official evaluation is restricted to studies 01–04. Use validation for all other studies.')"
    if i == 9:
        options += "\nARMS = 'CDAB'  # 'CD' trains only the 20 matched runs."
    cells = [
        md(f'# {slug[:2]}  ·  {title}\n\n**[Experiment guide](../docs/experiments.md) · [Reproduction](../docs/reproduction.md) · [Results](../result/)**\n\n{opening}\n\n### Run in Colab\n{intro}'),
        code(options+"""
PREVIEW_ONLY = False  # True needs no GPU and never opens the dataset.
assert MODE in ('smoke', 'full')"""),
        md("""## 1. Runtime and storage
The notebook uses Colab's PyTorch, pandas, NumPy and Matplotlib. Data, checkpoints, metrics and figures go to separate folders on Drive.
A run is shared only when its parameters match. Edit the common source and regenerate all notebooks if changing the protocol."""),
        *pieces('setup'),
        code("""if not PREVIEW_ONLY:
    DEVICE = require_gpu()
    ROOT = mount_project()
    print('Drive project:', ROOT)
    print('Python',sys.version.split()[0],'Torch',torch.__version__,'CUDA',torch.version.cuda)"""),
        md("""## 2. Experiment plan
Read the run table before launching. Rows marked saved will be validated before reuse.
Controls live in their original study folders regardless of which notebook runs first. A branch epoch count excludes the shared warm-up."""),
        *pieces('design'),
        code(("""PLANS = {9: plan(9, MODE, arms=ARMS)}""" if i == 9 else """PLANS = {i: plan(i, MODE) for i in STUDY_IDS}""")+"""
RUNS = list(dict.fromkeys(r for runs in PLANS.values() for r in runs))
print(len(RUNS),'unique runs or stages,',sum(r.epochs(MODE) for r in RUNS),'epochs before reuse')
if PREVIEW_ONLY:
    display(pd.DataFrame([dict(**asdict(r),id=r.key,epochs=r.epochs(MODE)) for r in RUNS]))
else:
    table = manifest(ROOT, MODE, RUNS)
    print('Remaining epochs:', int(table.loc[~table.saved,'epochs'].sum()))
    display(table)"""),
        md("""## 3. Handwriting split and training colors
The first run fetches the [Keras MNIST archive](https://github.com/keras-team/keras/blob/master/keras/src/datasets/mnist.py) into MyDrive/DL_Project3/data/.
Later sessions verify its SHA-256 digest and reuse it offline. A mismatched file is backed up before a verified replacement is installed.
Training and validation use distinct MNIST image IDs. Each image receives one color during training. Each digit has a primary palette index.
"""+("""Each arm places the counterexamples at offsets +1 to +6 in its own counts, modulo ten. Offsets 7–9 stay empty and form the common probe.
Each seed rotates the hue-ordered ring palette, reverses it for odd seeds and permutes the counterexample indices while preserving digit and color totals.""" if i == 9 else """The alternative offsets are 1 through K, modulo ten. Offsets 7–9 form the common probe. The two K = 9 controls have seen these combinations.
Every seed permutes the palette and counterexample indices while preserving digit and color totals.""")),
        *pieces('data'),
        code("""if not PREVIEW_ONLY:
    DATA = load_data(ROOT, MODE)
    tx, ty, vx, vy = DATA
    for r in RUNS:
        palette, colors, counts = assignment(ty, r)
    print('Training and validation images:',len(ty),len(vy))
    print('Counts for',r.key,'· rows = digits, columns = palette indices')
    display(pd.DataFrame(counts.numpy()))
    del tx, ty, vx, vy"""),
        md("""## 4. Model and evaluation metrics
The main classifier adapts the [2025 PRKAN attention path](https://arxiv.org/abs/2501.07032) and [public implementation](https://github.com/hoangthangta/All-KAN/blob/main/models/prkan.py) to RGB input.
The probe score averages digit accuracy over 30 fixed digit–color pairs. Flip rate compares each probe prediction to the dominant-color prediction for the same handwriting.
Both average over digits. Each seed is one replicate."""),
        *pieces('models'),
        *pieces('metrics','def experiment_config'),
    ]
    if not evaluate:
        if i in (5,6):
            cells += [md('## Policy comparison\nAdvantages are normalized within each image. The reference policy stays frozen for all six fine-tuning epochs.'),*pieces('rl')]
        train_cells = pieces('training','def fit(','def execute(',policy=i in (5,6))
        cells += [
            md("""## 5. Training
AdamW uses batch size 256, weight decay 0.0001 and a constant learning rate of 0.001.
The supervised studies run 20 epochs. The optional policy studies start from six epochs of CE and use six additional epochs at 0.0003 with a fresh optimizer.
Each checkpoint stores validation metrics on Drive. An interrupted run resumes at its most recent saved epoch."""),
            *train_cells,
            md("""### Launch the listed runs
Progress reports training seconds and validation probe accuracy. With MAX_NEW_RUNS set, re-run the launch cell to continue and run the summary cells after all jobs finish. Monitor the Colab runtime and the shared GPU-hour budget in docs/experiments.md."""),
            code("""if not PREVIEW_ONLY:
    READY = execute(ROOT, MODE, RUNS, DEVICE, DATA, MAX_NEW_RUNS)""")]
    else:
        cells += [
            md('## 5. Check completeness and release the test set\nTest evaluation requires full runs. The single opt-in is OPEN_TEST in the settings cell.'),
            *pieces('testing'),
            code("""if not PREVIEW_ONLY:
    READY = False
    missing = [r.key for r in RUNS if not completed(ROOT, MODE, r)]
    if missing:
        raise RuntimeError(f'Finish the missing runs before reviewing: {missing}')
    if OPEN_TEST:
        gray = final_evaluation(ROOT, MODE, RUNS, DEVICE)
    else:
        gray = DATA[2].numpy()
    READY = True""")]
    cells += [
        md("""## 6. Summaries and failure analysis
All values in the accuracy tables are percentages. Each paired effect is left minus right in percentage points. A negative change in flip rate means fewer changes.
A one-seed check has no sample standard deviation. The displayed heatmap and failures illustrate a single seed."""),
        *pieces('reporting','def chart(','def show_diagnostics('),
        code(("""SPLIT = 'test' if OPEN_TEST else 'validation'""" if evaluate else """SPLIT = 'validation'
if not PREVIEW_ONLY:
    gray = DATA[2].numpy()""")+"""
if not PREVIEW_ONLY and READY:
    for study, runs in PLANS.items():
        scores, paired = summarize(ROOT,MODE,runs,study,SPLIT)
        display(scores.round(3))
        display(paired[paired.metric.isin(['probe','all_colors','flip'])].round(3))
        # Choose by experiment design, never by test scores.
        first = min(r.seed for r in runs)
        selected = [r for r in runs if r.p == 5 and r.seed == first and r.k == 6]
        fallback = [r for r in runs if r.p == 5 and r.seed == first]
        example = (selected or fallback or runs[:1])[-1]
        learning_curve(ROOT,MODE,example)
        show_diagnostics(ROOT,MODE,example,SPLIT,gray)"""),
        md('### Interpretation\n'+closing+"""

**Provenance.** OpenAI Codex drafted these notebooks and supporting code. Claude (Anthropic) added the study 09 placement design and the probe error analysis. Review and verify them, document changes, and acknowledge external code and coding assistance in the course submission.""")]
    cells[-1:-1] = analyses(i)
    if evaluate:
        cells.insert(-1,code("""if not PREVIEW_ONLY and READY:
    output = ROOT/'result'/STUDIES[7]/MODE/SPLIT
    combined = all_ten_report(recorded(ROOT,MODE,RUNS,SPLIT), VIEWS, output, SPLIT)
    save_csv(output/'all_runs.csv',combined)
    save_json(output/'manifest.json',dict(version=VERSION,studies=list(STUDY_IDS),
              split=SPLIT,mode=MODE,ids=[r.key for r in RUNS]))
    print('Combined results:',output)
    if SPLIT == 'validation':
        hours = combined.measured_seconds.sum()/3600
        print(f'{hours:.3f} measured hours. Include setup, Drive transfers, test and idle time in the GPU budget.')"""))
    assert len({c['id'] for c in cells}) == len(cells)
    notebook = dict(nbformat=4, nbformat_minor=5,
                    metadata=dict(kernelspec=dict(name='python3',language='python',display_name='Python 3'),
                                  language_info=dict(name='python'),accelerator='GPU',colab=dict(name=slug+'.ipynb')),
                    cells=cells)
    path = HERE/f'{slug}.ipynb'
    if path.exists():
        existing = json.loads(path.read_text())
        if any(c.get('outputs') or c.get('execution_count') is not None for c in existing['cells']):
            print('Preserving executed notebook', path.name)
            return
        if existing == notebook:
            return
    path.write_text(json.dumps(notebook,indent=1,ensure_ascii=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('studies', nargs='*', type=int, help='Notebook numbers to rebuild (default: all)')
    args = parser.parse_args()
    for i,spec in enumerate(topics,1):
        if not args.studies or i in args.studies:
            build(i,*spec)
