# Results for 2D positional encoding with convolution padding (seed 0)

The `2d_pad_seed0` model achieved **30.52% exact token match** on the test set. The epoch 20 checkpoint had the lowest validation loss, **0.1482**, and a teacher-forced validation token accuracy of **95.85%**. Results are from one seed.

## Test set (10,284 cleaned formulas)

Evaluation used `best.pt` from epoch 20 and FP32 greedy decoding with a batch size of 32 and a limit of 300 generated tokens. Exact token match requires the entire generated sequence to match the whitespace-tokenized reference, which happened for 3,139 formulas.

| Metric | Score | Better when |
|---|---:|---|
| BLEU-4 (0 to 100) | 84.55 | Higher |
| Token edit distance / reference length, averaged over formulas | 0.1225 | Lower |
| Exact token match | 30.52% | Higher |

### By reference length

| Reference tokens | Formulas | Exact match | Total predicted length / total reference length |
|---|---:|---:|---:|
| 1–30 | 1,421 | 56.7% | 1.01 |
| 31–60 | 4,341 | 39.5% | 0.99 |
| 61–90 | 2,526 | 20.3% | 1.01 |
| 91–150 | 1,640 | 6.4% | 1.00 |
| 151+ | 356 | 0.0% | 0.88 |

Training and validation used a 150-token formula limit. The test set retained longer formulas. For the 356 formulas over 150 tokens, the predictions contained about 88% as many tokens in total as the references.

## Training curve

The losses are average cross-entropy per non-padding token. Validation token accuracy measures next-token prediction given the correct prefix at each step. Validation loss fell quickly in the first few epochs, improved more slowly later, and reached its minimum at epoch 20.

| Epoch | Train loss | Validation loss | Validation token accuracy |
|---:|---:|---:|---:|
| 1 | 2.8321 | 1.6700 | 61.38% |
| 2 | 1.1238 | 0.6561 | 82.83% |
| 3 | 0.6008 | 0.4162 | 88.77% |
| 4 | 0.4409 | 0.3426 | 90.59% |
| 5 | 0.3686 | 0.2911 | 92.03% |
| 6 | 0.3177 | 0.2494 | 93.07% |
| 7 | 0.2884 | 0.2183 | 93.84% |
| 8 | 0.2660 | 0.2272 | 93.76% |
| 9 | 0.2472 | 0.1946 | 94.50% |
| 10 | 0.2332 | 0.1857 | 94.86% |
| 11 | 0.2188 | 0.1824 | 94.85% |
| 12 | 0.2085 | 0.1768 | 95.00% |
| 13 | 0.2001 | 0.1691 | 95.29% |
| 14 | 0.1909 | 0.1861 | 94.71% |
| 15 | 0.1837 | 0.1544 | 95.69% |
| 16 | 0.1778 | 0.1524 | 95.76% |
| 17 | 0.1731 | 0.1552 | 95.66% |
| 18 | 0.1675 | 0.1749 | 95.18% |
| 19 | 0.1625 | 0.1491 | 95.84% |
| **20 (best)** | **0.1590** | **0.1482** | **95.85%** |

## Setup

| Item | Value |
|---|---|
| Positional encoding | Fixed sinusoidal 2D (row and column) |
| Encoder convolution padding | On. A 64 × 256 input gives an 8 × 32 feature grid |
| Padded image columns | Masked in decoder cross-attention |
| Model | 3 residual blocks (64/128/256 channels), 3 Transformer decoder layers, 8 heads, model width 256, FFN width 1024, dropout 0.1 |
| Parameters / vocabulary | 4,570,677 / 437 |
| Image preprocessing | Crop margins and resize to height 64. Training batch widths were rounded up to multiples of 64. Validation and test used per-batch maximum widths |
| Data after cleaning | Train 75,275 / validation 8,370 / test 10,284 (IM2LaTeX-100K Kaggle CSV mirror) |
| Optimizer | Adam, peak learning rate 3e-4, 4,000 warm-up steps followed by inverse-square-root decay, gradient clipping at 1.0 |
| Training | 20 epochs, batch size 32, 2,353 batches per epoch, 47,060 optimizer steps, seed 0 |
| Hardware and software | AMD Radeon RX 9070 XT, WSL2 Ubuntu 24.04, ROCm 7.2, PyTorch 2.9.1 |
| Training runtime settings | BF16 mixed precision with FP32 batch normalization, `MIOPEN_FIND_MODE=FAST`, 2 training data workers, 12 GiB GPU memory cap for the final worker |
| Training time | About 2 hours 43 minutes of recorded run time, including validation |

## Reproducibility notes

- **Resume points.** Training resumed after a pause at step 387. A second restart restored the step 1,150 checkpoint after the previous worker reached step 1,157. The GUI checkpoint restores model, optimizer, scheduler, random number state, and position within the epoch.
- **Checkpoint selection.** Training reached the 20-epoch limit. Early stopping used a patience of 3, minimum improvement of 0.001, and a minimum of 5 epochs. The best checkpoint was selected by the lowest recorded validation loss.
- **Test decoder.** Evaluation cached attention keys and values during greedy decoding. Its generated token IDs matched those of the original decoder on all 204 formulas checked across seven batches.

## Source files

- Training run `CSC413-Training/results/full_2d_pad_seed0_20261123_162740_446004/` contains `config.json`, `data-summary.json`, `status.json`, `metrics.jsonl`, `loss.png`, `console.log`, `best.pt`, and `last.pt`.
- Test run `csc413-seed0-cached-test/` contains `eval_test.json`, `predictions_test.jsonl`, and `decode_verification.json`.
