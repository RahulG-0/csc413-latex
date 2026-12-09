# Results: 1D positional encoding, with conv padding (seeds 0, 1, 2)

> **Superseded.** These runs used a 1D position bug: positions depended on the padded batch width, not each image's own width. Use [results_1d_pad_fixed.md](results_1d_pad_fixed.md) for the 1D results. Kept for reference.


Run names: `1d_pad_seed0`, `1d_pad_seed1`, `1d_pad_seed2` (averaged across 3 seeds).

## Test set (10,284 cleaned formulas)

Evaluated using `best.pt` per seed (seed 0: epoch 19, seed 1: epoch 18, seed 2: epoch 20, selected by validation loss) with greedy decoding up to 300 tokens.

| Metric | Seed 0 | Seed 1 | Seed 2 | Mean ± SD | Better when |
|---|---|---|---|---|---|
| BLEU-4 (0 to 100) | 64.34 | 67.57 | 67.72 | **66.54 ± 1.91** | Higher |
| Token edit distance / reference length (averaged over formulas) | 0.4009 | 0.3950 | 0.3481 | **0.3813 ± 0.0289** | Lower |
| Exact token match | 12.15% | 10.56% | 11.86% | **11.53% ± 0.85%** | Higher |
| Exact token match (`151+` tokens, `n=356`) | 0.0% | 0.0% | 0.0% | **0.0%** | Higher |

Exact token match measures whole-formula test accuracy; the per-token accuracy in the training curves below is computed on the validation set.

### By reference length

Each cell shows `Exact match % (total predicted length / total reference length)`.

| Reference tokens | Formulas | Seed 0 | Seed 1 | Seed 2 | 3-Seed Mean |
|---|---|---|---|---|---|
| 1-30 | 1,421 | 36.0% (1.24) | 32.2% (1.18) | 34.3% (1.10) | **34.2%** (1.17) |
| 31-60 | 4,341 | 15.4% (1.10) | 13.3% (1.08) | 15.2% (1.08) | **14.6%** (1.09) |
| 61-90 | 2,526 | 2.7% (1.15) | 1.9% (1.09) | 2.8% (1.10) | **2.5%** (1.11) |
| 91-150 | 1,640 | 0.2% (1.25) | 0.2% (1.13) | 0.2% (1.16) | **0.2%** (1.18) |
| 151+ | 356 | 0.0% (1.05) | 0.0% (0.99) | 0.0% (1.00) | **0.0%** (1.01) |

*(Note: Training and validation excluded formulas over 150 tokens, whereas the test set retains all 356 long formulas.)*

## Training curves

Losses are per token. Validation token accuracy uses teacher forcing (receiving ground-truth previous tokens), so it is not directly comparable to greedy test exact match.

| Epoch | Seed 0 Train / Val Loss (Val Acc) | Seed 1 Train / Val Loss (Val Acc) | Seed 2 Train / Val Loss (Val Acc) |
|---|---|---|---|
| 1 | 2.8584 / 1.7735 (58.51%) | 2.8320 / 1.8582 (56.60%) | 2.8253 / 1.8526 (56.65%) |
| 2 | 1.2768 / 0.8113 (78.05%) | 1.2930 / 0.7836 (78.67%) | 1.2975 / 0.7937 (78.92%) |
| 3 | 0.7611 / 0.6202 (82.69%) | 0.7637 / 0.5630 (83.81%) | 0.7768 / 0.5629 (83.96%) |
| 4 | 0.5986 / 0.4592 (86.51%) | 0.5979 / 0.4690 (85.86%) | 0.6049 / 0.4694 (86.19%) |
| 5 | 0.5132 / 0.4149 (87.51%) | 0.5124 / 0.4402 (86.79%) | 0.5183 / 0.4176 (87.56%) |
| 6 | 0.4594 / 0.3923 (88.10%) | 0.4632 / 0.3864 (88.31%) | 0.4643 / 0.3905 (88.16%) |
| 7 | 0.4211 / 0.3516 (89.26%) | 0.4253 / 0.3699 (88.75%) | 0.4253 / 0.3764 (88.67%) |
| 8 | 0.3929 / 0.3337 (89.76%) | 0.3961 / 0.3446 (89.46%) | 0.3964 / 0.3624 (89.02%) |
| 9 | 0.3700 / 0.3226 (90.05%) | 0.3732 / 0.3347 (89.80%) | 0.3744 / 0.3202 (90.21%) |
| 10 | 0.3514 / 0.3169 (90.21%) | 0.3546 / 0.3125 (90.41%) | 0.3548 / 0.3197 (90.18%) |
| 11 | 0.3354 / 0.3011 (90.78%) | 0.3389 / 0.3975 (88.39%) | 0.3398 / 0.2952 (91.01%) |
| 12 | 0.3222 / 0.3029 (90.68%) | 0.3256 / 0.2920 (90.98%) | 0.3256 / 0.2952 (90.92%) |
| 13 | 0.3104 / 0.2889 (91.16%) | 0.3138 / 0.2975 (90.89%) | 0.3130 / 0.2930 (91.08%) |
| 14 | 0.2991 / 0.2784 (91.45%) | 0.3034 / 0.3013 (90.84%) | 0.3036 / 0.2815 (91.45%) |
| 15 | 0.2901 / 0.3070 (90.74%) | 0.2943 / 0.2822 (91.35%) | 0.2938 / 0.3331 (90.25%) |
| 16 | 0.2825 / 0.2656 (91.84%) | 0.2861 / 0.2755 (91.50%) | 0.2856 / 0.2714 (91.74%) |
| 17 | 0.2745 / 0.2803 (91.41%) | 0.2773 / 0.2617 (91.95%) | 0.2775 / 0.2704 (91.75%) |
| **18** | 0.2678 / 0.2673 (91.82%) | **0.2709 / 0.2592 (91.99%) [best]** | 0.2710 / 0.2605 (92.08%) |
| **19** | **0.2618 / 0.2554 (92.17%) [best]** | 0.2647 / 0.2648 (91.92%) | 0.2643 / 0.2643 (91.92%) |
| **20** | 0.2561 / 0.2786 (91.56%) | 0.2588 / 0.2633 (91.99%) | **0.2591 / 0.2535 (92.28%) [best]** |

## Setup

| Item | Value |
|---|---|
| Positional encoding | Fixed sinusoidal 1D (flattened row-major feature grid `i * W' + j`) |
| Encoder conv padding | On (default). A 64×256 input produces an 8×32 feature grid |
| Padded image columns | Masked in cross-attention |
| Model | 3 residual blocks (64/128/256), 3 decoder layers, 8 heads, width 256, FFN 1024, dropout 0.1 |
| Parameters / vocabulary | 4,570,677 / 437 |
| Images | Margins cropped, resized to height 64, batch width padded to batch max |
| Data after cleaning | Train 75,275 / validation 8,370 / test 10,284 (Kaggle CSV mirror) |
| Optimizer | Adam, peak learning rate 3e-4, 4,000 warm-up steps then inverse square root decay, gradient clip 1.0 |
| Training | 20 epochs, batch size 32, 2,353 batches per epoch, seeds 0, 1, 2 |
| Hardware | NVIDIA GeForce RTX 5070 Ti (16 GB), Windows 11, Python 3.11 + CUDA PyTorch |
| Precision & workers | Seed 0: `fp32`, `num_workers=0`; Seed 1 (from epoch 4) & Seed 2: `--amp` (`bf16`), `--num-workers 4` |
| Runtime | Seed 0: ~2.75 hours (~495s/epoch); Seed 1 (epochs 4–20) & Seed 2: ~1.2–1.4 hours per seed (~212–255s/epoch) |

## Reproducibility notes

- **Pause / resume & precision:** Seed 0 ran uninterrupted in `fp32` (`num_workers=0`). Seed 1 paused during epoch 4 and resumed from the saved epoch 3 checkpoint (`last.pt`) with `--num-workers 4 --amp` (`bf16`); Seed 2 ran uninterrupted with `--num-workers 4 --amp` (`bf16`). All three seeds converged to nearly identical validation loss (`0.2535–0.2592`) and test metrics.

## Source files

- Training and test runs results/runs/1d_pad_seed0/, results/runs/1d_pad_seed1/, and results/runs/1d_pad_seed2/ each contain config.json, metrics.jsonl, eval_test.json, predictions_test.jsonl, best.pt, and last.pt.