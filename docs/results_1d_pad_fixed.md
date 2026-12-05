# Results: 1D positional encoding with the position fix, conv padding (3 seeds)

Run names: `1d_pad_seed0`, `1d_pad_seed1`, `1d_pad_seed2`. These are the **fixed 1D** runs. They reuse the same folder names as the earlier 1D runs in `results_1d_pad.md`, so keep the two sets apart when sharing files.

## The fix

1D gives each grid cell the position `k = row * width + col`. The earlier code used the width of the padded batch, not the image's own width. In a batch, 96% of test images are narrower than the widest image (median 25 extra grid columns, 90th percentile 119). So the same image got different positions depending on what it was batched with, and every row after the first was shifted. For example, row 7 moved by about 175 positions at the median.

Now `width` is each image's own grid width, taken from the column mask (`GridPE1D` in `src/models/posenc.py` and `ImageToLatex.encode` in `src/models/model.py`). An image now gets the same positions whatever it is batched with. 2D was not affected, because its row and column positions do not depend on the width.

Tests in `tests/test_models.py`:
- `test_1d_pe_uses_each_images_own_width`
- `test_encoding_does_not_depend_on_batch_padding`, for 1D and 2D. It encodes an image alone and again padded next to a wider image, then checks that the outputs match. The 1D case fails with the old code and passes with the fix.

## Test set (10,284 cleaned formulas)

Checkpoint: `best.pt` for each seed (chosen by validation loss). Greedy decoding, maximum 300 tokens.

| Seed | Exact token match | BLEU-4 (0 to 100) | Token edit distance / reference length |
|---|---|---|---|
| 0 | 13.94% | 74.06 | 0.3005 |
| 1 | 13.54% | 71.82 | 0.3036 |
| 2 | 13.96% | 72.77 | 0.3219 |
| **Mean ± SD** | **13.81% ± 0.24** | **72.88 ± 1.13** | **0.309 ± 0.012** |

Higher is better for exact match and BLEU; lower is better for edit distance. SD is the sample standard deviation across the 3 seeds.

### Compared with the other runs

| Model | Seeds | Exact match | BLEU-4 | Edit distance |
|---|---|---|---|---|
| 1D padded, before the fix (`results_1d_pad.md`) | 3 | 11.53% ± 0.85 | 66.54 | not reported |
| **1D padded, fixed (this file)** | 3 | **13.81% ± 0.24** | **72.88 ± 1.13** | **0.309 ± 0.012** |
| 2D no padding (`results_2d_nopad.md`) | 1 | 28.96% | 83.05 | 0.144 |
| 2D padded (`results_2d_pad.md`) | 1 | 30.52% | 84.55 | not reported |

The fix raises 1D exact match by about 2.3 points and BLEU by about 6, more than the spread between seeds. 1D is still far behind 2D: about half the exact match and about twice the edit distance. So the batch-width bug explains only a small part of the 1D vs 2D gap.

Caveats: the 2D rows are one seed each, and the 2D padded run used a slightly different setup (see its file).

### By reference length (exact match)

| Reference tokens | Formulas | Fixed 1D seed 0 | Seed 1 | Seed 2 | Fixed 1D mean | 2D no padding (seed 0) |
|---|---|---|---|---|---|---|
| 1-30 | 1,421 | 43.1% | 41.5% | 41.0% | 41.9% | 57.3% |
| 31-60 | 4,341 | 17.2% | 16.5% | 17.5% | 17.1% | 37.5% |
| 61-90 | 2,526 | 2.8% | 3.2% | 3.6% | 3.2% | 18.1% |
| 91-150 | 1,640 | 0.3% | 0.4% | 0.3% | 0.3% | 4.8% |
| 151+ | 356 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

The gap grows with formula length: 1D loses about a quarter of 2D's exact match on short formulas and almost all of it from 61 tokens up.

### Outputs that hit the 300-token cap

| Run | Outputs at the cap (of 10,284) |
|---|---|
| Fixed 1D seed 0 / 1 / 2 | 170 / 216 / 201 |
| 2D no padding seed 0 | 111 |

These are mostly runaway repeated output. 1D produces almost twice as many as 2D.

## Training

| Seed | Best epoch | Best validation loss | Validation token accuracy at best epoch |
|---|---|---|---|
| 0 | 19 | 0.2497 | 92.41% |
| 1 | 20 | 0.2497 | 92.42% |
| 2 | 19 | 0.2513 | 92.50% |

For reference, the earlier 1D runs ended at validation loss 0.2535 to 0.2592, and 2D no padding reached 0.1740. Token accuracy is teacher-forced, so it is not comparable to exact match.

## Setup

Same model, data and optimizer as `results_2d_nopad.md`, except:

| Item | Value |
|---|---|
| Positional encoding | Fixed sinusoidal 1D, `k = row * (image's own grid width) + col` |
| Encoder conv padding | On |
| Precision | BF16 autocast (`--amp`) |
| Training | 20 epochs, batch size 32, seeds 0, 1, 2, no pauses |
| Command | `python scripts/train.py --pe 1d --conv-padding --amp --seed $SEED --num-workers 6` |
| Environment settings | `MIOPEN_FIND_MODE=FAST`, `GPU_MEM_FRACTION=0.75` |
| Time | About 2 hours 15 minutes of training per seed (about 400 s per epoch); test evaluation about 24 to 27 minutes per seed |

Batch width is rounded up to a multiple of 64, as in the 2D no-padding run.

## Source files

These are in `results/`, which git ignores, so share them separately.

- `results/runs/1d_pad_seed{0,1,2}/`: `config.json`, `metrics.jsonl`, `eval_test.json`, `predictions_test.jsonl`, `best.pt`, `last.pt`
- `results/train_1d_pad_fixed_seed{0,1,2}.log`
- `results/eval_test_1d_pad_fixed_seed{0,1,2}.log` (seed 1 was stopped partway once and rerun from the start; the log holds the complete rerun)
