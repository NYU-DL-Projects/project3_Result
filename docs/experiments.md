# Experiment guide

[Paper](../report.pdf) · [Reproduction](reproduction.md) · [Evaluation protocol](evaluation_protocol.md) · [Results](../result/)

## Data and controls

We used [Keras MNIST](https://keras.io/api/datasets/mnist/). Split seed 181 determines a permutation within each digit in the 60,000-image training partition. Each digit contributes 4,800 training and 400 validation images. The other 8,000 images stay unused for balance. The 10,000 official test images remain separate.

The grayscale intensity multiplies a three-channel foreground color. The RGB components are `0.5 + 0.46 cos(2π(i/10 + c/3))` for hue index `i = 0…9` and channel `c = 0, 1, 2`. The background remains black. Within a palette, all ten vectors have equal channel sum and Euclidean norm.

For digit `d` and offset `j` the palette entry is `(d+j) mod 10`. Offset 0 is dominant. In the main grid, the extra offsets are 1 through K, and offsets 7, 8 and 9 are reserved. Each seed permutes the palette and ranks the images once. Raising the rate retains every earlier exception. Varying K at fixed rate recolors the same exception IDs.

![Training counts at a 5% budget](../assets/experiment_design.png)

At 5%, every color occurs with 4,560 examples of its dominant digit and 240 others. Color-only top-1 accuracy stays at 95%. The optimal color-only cross-entropy changes because the remaining mass is divided among more labels. For exception fraction p, the minimum is `−(1−p) ln(1−p) − p ln(p/K)` nats. K values 1, 3 and 6 give 0.199, 0.253 and 0.288 nats. The placement analysis uses empirical counts for its uneven allocations.

## Training recipe

| Component | Setting |
|---|---|
| Base model | PRKAN attention trained from scratch, 2,352 → 64 → 10, 156,092 parameters |
| Layer | Eight Gaussian bases per scalar, attention across features, LayerNorm, SiLU, linear output |
| Optimizer | AdamW, weight decay 0.0001, batch 256, 188 updates per epoch |
| Main runs | Cross-entropy (CE), learning rate 0.001, 20 epochs, final checkpoint for comparisons |
| Fine-tuning | Six CE warm-up epochs at 0.001, then six epochs per branch with a fresh AdamW at 0.0003 |
| Randomness | Palette and image ranks use 501 + seed, initialization uses 9,000 + seed, shuffling uses 60,000 + 100 × seed + total epoch |
| Hardware | Original full runs used a Colab NVIDIA L4. Each run saves the environment in `runtime.json`. |

## Experiment grid

Counts include reused controls in the first column and count each fitted model or branch once in the second. Rates are percentages of the full training split. All studies use seeds 0–2 unless indicated.

| Study | Runs compared | New runs | Settings varied and purpose |
|---|---:|---:|---|
| [01](../notebooks/01_baselines.ipynb) | 9 | 9 | (rate, K) = (0, 0), (1, 9), (90, 9). Compare perfect, 99% aligned and independent controls across all colors. |
| [02](../notebooks/02_quantity.ipynb) | 21 | 18 | Rates 0, 0.5, 1, 2, 5, 10 and 20. Use K = 1 at positive rates. Compare accuracy on the familiar alternative and held-out pairs. |
| [03](../notebooks/03_diversity.ipynb) | 75 | 57 | Six positive rates × K = 1, 3, 6. At 5% extend every K to seeds 0–9. Pair the same handwriting and training conditions. |
| [04](../notebooks/04_weighting.ipynb) | 36 | 18 | Rates 1 and 5 × K = 1, 3, 6 × ordinary or weighted CE. With p a fraction, give exceptions weight 0.5/p and aligned images 0.5/(1−p). The generator supplies group labels. |
| [05](../notebooks/05_grpo.ipynb) | 30 | 30 | Rates 1 and 5, K = 6. Six warm-ups, then CE, weighted CE, GRPO or weighted GRPO. Compare matched optimizer updates. |
| [06](../notebooks/06_uncertainty.ipynb) | 30 | 12 | Same rates and K as 05. Compare a fixed top-two gap ≤ 0.10 with randomly matched counts within each group, reusing the warm-up and both weighted controls. |
| [07](../notebooks/07_architectures.ipynb) | 36 | 27 | At 5%, compare K = 1, 3, 6 with PRKAN, MLP, two-convolution CNN and small ViT. Share the training recipe. |
| [08](../notebooks/08_evaluation.ipynb) | 171 validation, 102 test | 0 | Aggregate final predictions and compute paired, per-cell and consistency metrics. Official scope is 01–04. |
| [09](../notebooks/09_placement.ipynb) | 40 | 40 | Four ordered-palette arms × seeds 10–19. Preserve the same images near offset 8 for C and D. |
| [10](../notebooks/10_unseen_hues.ipynb) | 30 | 0 | Reuse 5% PRKAN CE models from 02–03, K = 1, 3, 6, seeds 0–9. Compare 22 recolorings per validation image. |

The 211 distinct runs or stages cover **3,632 epochs**. Training and validation took 2,057.84 seconds in 01–07 and 522.48 seconds in 09, totaling **2,580.32 seconds (0.72 L4 GPU-hours)**. That total includes the 1,320.20 seconds for the 102 core models. It excludes setup, reruns, transfers, idle time and separate evaluations in 08 and 10.

## How to read the extensions

**GRPO.** Each example has eight categorical guesses and binary correctness rewards. We normalize rewards within a group, use a 0.2 clip threshold and a 0.01 KL penalty against the frozen warm-up. All-equal rewards yield zero relative advantage. The 95–99% range in the paper rounds the four condition means, each pooling three seeds and six epochs. Study 06 fixes the routing mask before tuning.

**Placement.** The same ten hues are now ordered on a ring, rotated by seed and reversed on alternating seeds. Each digit retains 4,560 dominant examples and the following allocations of 240 exceptions.

| Arm | +1 | +2 | +3 | +4 | +5 | +6 |
|---|---:|---:|---:|---:|---:|---:|
| A | 240 | 0 | 0 | 0 | 0 | 0 |
| B | 0 | 0 | 0 | 0 | 0 | 240 |
| C | 40 | 0 | 120 | 0 | 40 | 40 |
| D | 40 | 40 | 40 | 40 | 40 | 40 |

A and B preserve both the top-1 accuracy and the minimum color-only loss. For offset 7, the nearest training color moves from three steps away to one. For offset 8, the usual color at offset 0 stays two steps away. B adds an equally close color at offset 6 on the other side. C and D preserve all examples within three ring steps of offset 8. D minus C at offset 8 is the central placement comparison. [Paired placement results](../result/09_placement/full/validation/placement_paired.csv)

**New hues.** We rotate the whole palette by 18°, placing each new hue halfway between two original hues. The grays use equal channels of 0.5 or √(0.25 + 0.46²/2), preserving the original channel sum or norm, respectively. The first ten views replay offsets by digit. The next ten use fixed new hues for all digits. The final two are the gray controls. These are post hoc validation measurements.
