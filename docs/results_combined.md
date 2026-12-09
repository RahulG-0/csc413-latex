# Combined encoder and decoding experiment

The combined model uses the padded 2D encoder with asymmetric max pooling in the last CNN block. A 64×256 input yields a 16×32 grid for decoder cross-attention. Visual self-attention aggregates global context over an 8×32 grid formed by pooling pairs of rows. The attention updates are shared back onto the 16×32 grid.

## Test results

All three rows use the same 10,284 test formulas and the same exact token match definition.

| Model and decoder | Exact match ↑ | BLEU-4 ↑ | Normalized token edit distance ↓ |
|---|---:|---:|---:|
| Padded 2D baseline + greedy | 30.52% | 84.55 | 0.1225 |
| Padded 2D + visual self-attention + greedy | 32.74% | 84.55 | 0.1270 |
| Combined model + Beam-4 | **35.64%** | **85.68** | **0.0935** |

The combined configuration correctly decoded 3,665 formulas, up from 3,367 for the self-attention checkpoint with greedy decoding. Of the individual predictions, 594 changed from incorrect to correct and 296 changed from correct to incorrect. Exact match in the 91–150 token group rose from 6.59% to 10.06%. Both models scored 0% exact match for formulas over 150 tokens.

## Validation selection

We sampled 768 validation formulas with random seed 413. The winner was selected by maximum exact match, then minimum edit distance, then smaller beam width. Only the winner was evaluated on the full test split in this run.

| Checkpoint | Decoder | Exact match | BLEU-4 | Normalized token edit distance |
|---|---|---:|---:|---:|
| Starting self-attention | Greedy | 36.59% | 87.59 | 0.0896 |
| Starting self-attention | Beam-4 | 37.63% | 87.99 | 0.0760 |
| Fine-tuned combined | Greedy | 39.97% | 88.81 | 0.0705 |
| Fine-tuned combined | Beam-4 | **41.15%** | **88.90** | **0.0666** |

The model was warm-started from the epoch 19 self-attention checkpoint and fine-tuned with a fresh Adam optimizer. We ran eight epochs at seed 0 using BF16, batch size 32, peak LR 0.00006, 500 warm-up steps, and a decoding limit of 300 tokens. Training widths were aligned to 64 pixels. Validation and test used per-batch widths. The epoch 8 checkpoint had the lowest validation loss, 0.1240. Beam-4 used length penalty 0.6.

These runs use one training seed. The checkpoint comparison combines asymmetric pooling with eight more training epochs, so the contribution of pooling alone requires a matched additional-training control.

## Reproduce the evaluation

Place the IM2LaTeX data in `data/` as described in the README. Put the shared weights in the repository's ignored `results/` directory.

```bash
python scripts/evaluate.py --run-dir results --checkpoint submission.pt --split test --batch-size 8 --width-multiple 1 --num-workers 0
```

`submission.pt` stores its selected Beam-4 settings. The starting checkpoint, `parent-self-attention.pt`, is shared separately for warm-starting.

```bash
python scripts/train.py --pe 2d --seed 0 --asym-pool --encoder-self-attention --init-checkpoint results/parent-self-attention.pt --epochs 8 --batch-size 32 --peak-lr 0.00006 --warmup-steps 500 --amp --num-workers 2 --checkpoint-encoder-width 1344
python scripts/select_and_test.py --parent-checkpoint results/parent-self-attention.pt --combined-checkpoint results/runs/2d_pad_seed0_pool2x2-2x2-1x2_encsa_warm/best.pt --output-dir results/combined-selection
```

The standalone CLI saves epoch checkpoints. The desktop runner used for the recorded experiment also supported mid-epoch resume and a per-process GPU budget. The CLI accepts the existing `GPU_MEM_FRACTION` environment variable.
