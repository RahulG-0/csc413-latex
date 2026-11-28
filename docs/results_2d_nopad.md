# Results: 2D positional encoding, no conv padding (seed 0)

Run name: `2d_nopad_seed0`. One seed only. The padded 2D and 1D comparisons are not included here.

## Test set (10,284 cleaned formulas)

Checkpoint: `best.pt` (epoch 18, chosen by validation loss). Greedy decoding, maximum 300 tokens.

| Metric | Score | Better when |
|---|---|---|
| BLEU-4 (0 to 100) | 83.05 | Higher |
| Token edit distance / reference length, averaged over formulas | 0.1444 | Lower |
| Exact token match | 28.96% | Higher |

Exact token match is the whole-formula test accuracy. Test loss and per-token test accuracy have not been calculated; the token accuracy in the training curve is on the validation set.

### By reference length

| Reference tokens | Formulas | Exact match | Total predicted length / total reference length |
|---|---|---|---|
| 1-30 | 1,421 | 57.3% | 1.04 |
| 31-60 | 4,341 | 37.5% | 1.00 |
| 61-90 | 2,526 | 18.1% | 1.00 |
| 91-150 | 1,640 | 4.8% | 1.01 |
| 151+ | 356 | 0.0% | 0.94 |

Training and validation excluded formulas over 150 tokens. The test set keeps them. This run does not show why exact match is 0% on that group.

## Training curve

Losses are per token. Token accuracy is teacher-forced (the model receives the correct previous tokens), so it is not comparable to exact match.

| Epoch | Train loss | Validation loss | Validation token accuracy |
|---|---|---|---|
| 1 | 2.8642 | 1.8514 | 57.65% |
| 2 | 1.2418 | 0.7496 | 80.86% |
| 3 | 0.6770 | 0.5423 | 85.98% |
| 4 | 0.5042 | 0.3741 | 89.94% |
| 5 | 0.4160 | 0.3099 | 91.63% |
| 6 | 0.3668 | 0.2924 | 92.11% |
| 7 | 0.3310 | 0.2757 | 92.52% |
| 8 | 0.3021 | 0.2602 | 92.85% |
| 9 | 0.2790 | 0.2304 | 93.64% |
| 10 | 0.2612 | 0.3047 | 91.87% |
| 11 | 0.2479 | 0.2189 | 94.02% |
| 12 | 0.2370 | 0.2005 | 94.58% |
| 13 | 0.2310 | 0.2329 | 93.76% |
| 14 | 0.2230 | 0.1921 | 94.73% |
| 15 | 0.2144 | 0.1956 | 94.66% |
| 16 | 0.2069 | 0.2066 | 94.32% |
| 17 | 0.2009 | 0.1862 | 94.92% |
| **18 (best)** | **0.1949** | **0.1740** | **95.26%** |
| 19 | 0.1888 | 0.2261 | 93.87% |
| 20 | 0.1842 | 0.1742 | 95.34% |

## Setup

| Item | Value |
|---|---|
| Positional encoding | Fixed sinusoidal 2D (row and column) |
| Encoder conv padding | Off. A 64×256 input gives a 4×28 feature grid (8×32 with padding) |
| Padded image columns | Masked in cross-attention |
| Model | 3 residual blocks (64/128/256), 3 decoder layers, 8 heads, width 256, FFN 1024, dropout 0.1 |
| Parameters / vocabulary | 4,570,677 / 437 |
| Images | Margins cropped, resized to height 64. Batch width rounded up to a multiple of 64 |
| Data after cleaning | Train 75,275 / validation 8,370 / test 10,284 (Kaggle CSV mirror) |
| Optimizer | Adam, peak learning rate 3e-4, 4,000 warm-up steps then inverse square root decay, gradient clip 1.0 |
| Training | 20 epochs, batch size 32, 2,353 batches per epoch, seed 0 |
| Hardware | AMD RX 9070 XT (16 GB), WSL2 Ubuntu 24.04, ROCm 6.4.2, PyTorch 2.9.1 |
| Environment settings | `MIOPEN_FIND_MODE=FAST`, `GPU_MEM_FRACTION=0.75`, 6 data workers |
| Time | About 7.3 hours of training (sum of epoch times, including validation); test evaluation about 14 minutes |

## Reproducibility notes

- **Pause:** training stopped after epoch 6 and resumed from the saved checkpoint. Model, optimizer and learning-rate schedule were restored. Random number state and data-shuffling position were not, so batch order differs from an uninterrupted run.
- **Config file:** the run's `config.json` shows `cfg.model.conv_padding: true`. That is the shared default. The command-line setting `args.conv_padding: false` overrides it, and this run used no padding.
- **Code version:** the run used local changes that were not committed at the time of writing: batch width rounding and the GPU memory limit. The evaluation script also gained the memory limit and progress messages. Compared runs should use the same batch width rounding.

## Source files

These are in `results/`, which git ignores, so share them separately.

- `results/runs/2d_nopad_seed0/`: `config.json`, `metrics.jsonl`, `eval_test.json`, `predictions_test.jsonl`, `best.pt`, `last.pt`
- `results/train_2d_nopad_seed0.log` (also contains two earlier failed starts; the real run begins at the 14:46:05 start line on Nov 26, 2026)
- `results/eval_test_2d_nopad_seed0.log`
