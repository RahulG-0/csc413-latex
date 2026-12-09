# Does Layout Matter? Isolating the Effect of 2D Positional Encoding on Image-to-LaTeX Recognition

The combined experiment adds asymmetric pooling, visual self-attention, and cached beam decoding. See [the combined results and reproduction commands](docs/results_combined.md).

CSC413 final project · University of Toronto Mississauga

**Team:** Rahul Guru Kiran · Du Cheng · Manvir Khosa · George Ghobros

## Summary

Image-to-LaTeX recognition takes a greyscale image of a printed formula and generates the LaTeX token sequence that renders it. Math is two-dimensional (`x^2` vs `x_2` differ only in vertical position), and recent models add a 2D positional encoding (PE) to image features, but always alongside other architectural changes. We run a **controlled ablation** that changes only the positional encoding.

**Question:** holding everything else fixed, does encoding the row and column of each image feature improve recognition, and for which kinds of formulas?

## Approach

Dataset: [IM2LaTeX-100K](https://www.kaggle.com/datasets/shahrukhkhan/im2latex100k) (Deng et al., 2017), Kaggle mirror. Train/val/test: 75,275 / 8,370 / 10,355 pairs.

| Component | Setup (identical in both models) |
|---|---|
| Encoder | CNN, 3 residual blocks (64/128/256 ch), 2x2 max-pool each, so a 64x256 image gives an 8x32 grid, d = 256 |
| Decoder | Transformer, 3 layers, 8 heads, d = 256, FFN 1024, dropout 0.1, cross-attention to image grid |
| Training | Teacher forcing, cross-entropy, Adam (peak LR 3e-4, 4k warm-up, inverse-sqrt decay), 20 epochs, batch 32, 3 seeds |
| Decoding | Greedy, up to 300 tokens |

**The only difference** is how the feature grid gets positions (fixed sinusoidal, so same parameter count):

- **Full model (2D):** `[PE_row(i) ; PE_col(j)]`, with half the dimensions for the row and half for the column.
- **Baseline (1D):** flatten the grid and use `PE(k)` with `k = i*W' + j`, so vertical neighbours end up `W'` apart.

## Evaluation

- BLEU-4, normalized token edit distance, exact match
- Exact match broken down by structure: fractions, superscripts/subscripts, arrays, none, and by count of vertical constructs
- Results with and without the 83 test formulas that also appear in train
- Long test formulas (>150 tokens, 356 of them) reported separately
- If time allows: rendered-image comparison and cross-attention visualizations

**Hypothesis:** the 2D model's advantage grows with the amount of vertical structure.

## Preprocessing summary

Remove blank formulas and rows whose image is missing, whitespace-tokenize formulas, and build the vocabulary from training tokens only (minimum count 5; other tokens map to `<unk>`; reserved `<pad>`, `<bos>`, `<eos>`, and `<unk>`). Crop near-white image margins, resize to height 64 with aspect ratio kept, pad image widths within batches (optionally using width buckets), and scale grayscale pixels to `[0, 1]`.

## Repository layout

```
.devcontainer/   Codespaces / dev container config
configs/         shared config (splits, vocab, hyperparameters) used by both models
latex-template/  NeurIPS 2026 template and project paper (paper.tex)
src/data/        loading, tokenization, vocab, image preprocessing, batching   (George)
src/models/      CNN encoder, positional encodings, Transformer decoder        (Manvir, Rahul)
src/eval/        decoding, metrics, per-structure subsets, visualizations      (Du)
scripts/         train / evaluate entry points
tests/           shape and sanity tests
data/            dataset goes here (git-ignored)
results/         logs, checkpoints, tables, figures (git-ignored except .gitkeep)
```

## Quickstart: from clone to a trained model

```bash
# 1. clone and enter the repo
git clone https://github.com/RahulG-0/csc413-latex.git && cd csc413-latex

# 2. environment (Python 3.10-3.12)
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # installs a default torch; for a GPU see "Training on a Windows + AMD GPU" / pytorch.org

# 3. get the data (not in git): download the Kaggle IM2LaTeX-100K mirror and extract into data/
#    kaggle datasets download -d shahrukhkhan/im2latex100k -p data --unzip
#    expected: data/im2latex_{train,validate,test}.csv and data/formula_images_processed/formula_images_processed/*.png

# 4. check everything works (about 30 s)
python -m pytest -q

# 5. smoke test on 64 formulas; loss should fall close to zero
python scripts/train.py --pe 2d --subset 64 --epochs 30 --batch-size 16 --warmup-steps 50 --peak-lr 1e-3

# 6. full training run for YOUR variant (pick one line, change --seed to 0, 1, 2 for the three seeds)
python scripts/train.py --pe 2d --seed 0                      # Du:     2D PE, conv padding
python scripts/train.py --pe 2d --no-conv-padding --seed 0    # Rahul:  2D PE, no conv padding
python scripts/train.py --pe 1d --seed 0                      # Manvir: 1D PE, conv padding

# 7. evaluate on the test split
python scripts/evaluate.py --run-dir results/runs/2d_pad_seed0 --split test
```

Outputs land in `results/runs/<variant>_seed<N>/`: `metrics.jsonl` (per-epoch train/val loss and token accuracy), `best.pt` and `last.pt`, and after evaluation `eval_test.json` plus `predictions_test.jsonl`. The first run builds `results/vocab.json` from the full training split and caches image widths in `results/widths_cache.json`; everyone shares the same vocabulary logic. If a run is interrupted, add `--resume` to continue from `last.pt`. `results/` is git-ignored, so share finished `eval_test.json` files (not checkpoints) with whoever writes up the results.

## Setup

### GitHub Codespaces (recommended)

1. Push this repo to GitHub, then **Code → Codespaces → Create codespace on main**.
2. The dev container installs Python 3.11 and `requirements.txt` automatically.
3. Note: default Codespaces machines have no GPU. Use them for development and small-subset runs, and train the full models on a GPU machine (e.g. Colab or a lab machine).

### Local

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Data

1. Download the dataset from the [Kaggle mirror](https://www.kaggle.com/datasets/shahrukhkhan/im2latex100k) (needs a Kaggle account; or `kaggle datasets download -d shahrukhkhan/im2latex100k`).
2. Extract it under `data/`. The configured layout expects `data/images/`, `data/im2latex_formulas.lst`, and the three split manifests `im2latex_train.lst`, `im2latex_validate.lst`, and `im2latex_test.lst`. Split rows must contain an image ID and a zero-based line index into the formulas file. Image IDs may include an extension; otherwise `.png`, `.jpg`, `.jpeg`, and `.bmp` are tried.
3. If the mirror uses different names or directories, update `data.formulas_file`, `data.image_dir`, and `data.splits` in `configs/config.yaml`.
4. The Kaggle mirror ships as CSVs (`im2latex_{train,validate,test}.csv` with `formula,image` columns) plus `formula_images_processed/formula_images_processed/*.png`. With `data.format: auto` (the default) the loader uses the `.lst` layout if `data/im2latex_formulas.lst` exists and the CSV layout otherwise (`data.csv_splits`, `data.csv_image_dir`). `data/` is git-ignored, so each person keeps their own copy.

### Run

```bash
python -m pytest tests                                   # sanity tests
python -m src.data.inspect --config configs/config.yaml  # audit, vocab, duplicates, EDA (.lst layout)

# train one variant (see "Model variants"); checkpoints and logs go to results/runs/<name>/
python scripts/train.py --pe 2d --seed 0
python scripts/train.py --pe 2d --no-conv-padding --seed 0
python scripts/train.py --pe 1d --seed 0

# quick smoke test (64 formulas, should overfit in a minute or two on a GPU)
python scripts/train.py --pe 2d --subset 64 --epochs 30 --batch-size 16 --warmup-steps 50 --peak-lr 1e-3

# evaluate a trained run on the test split (BLEU-4, edit distance, exact match)
python scripts/evaluate.py --run-dir results/runs/2d_pad_seed0 --split test
```

Useful `train.py` flags: `--seed`, `--epochs`, `--batch-size`, `--subset N`, `--max-steps N`, `--resume`, `--amp` (bf16), `--num-workers`, `--data-root` (point at a fast local copy of `data/`).

### Model variants

The model (`src/models/`) has two switches; everything else is identical across runs and comes from `configs/config.yaml`.

| Run name | Command | Positional encoding | Encoder conv layers |
|---|---|---|---|
| `2d_pad_seed*` | `--pe 2d` | 2D `[PE(row); PE(col)]` | 3x3 convs with padding (base model, 64x256 image -> 8x32 grid) |
| `2d_nopad_seed*` | `--pe 2d --no-conv-padding` | 2D | valid 3x3 convs, no padding (64x256 -> 4x28 grid) |
| `1d_pad_seed*` | `--pe 1d` | 1D `PE(i*W' + j)` | with padding |

Padded image columns are always masked out of cross-attention. Training uses teacher forcing and cross-entropy (pad ignored), Adam with linear warm-up and inverse-sqrt decay, gradient clipping at 1.0, and keeps the checkpoint with the lowest validation loss.

### Current work split

| Person | Variant / area |
|---|---|
| George | dataset pipeline |
| Du | base model: 2D PE with conv padding |
| Rahul | 2D PE without conv padding |
| Manvir | 1D PE model |

### Training on a Windows + AMD GPU

Native Windows ROCm hung inside MIOpen (conv/batch-norm) on an RX 9070 XT. WSL2 (Ubuntu 24.04) with ROCm 6.4 worked: create a venv there, `pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm6.4`, then replace `torch/lib/libhsa-runtime64.so` with `/opt/rocm/lib/libhsa-runtime64.so.1.*` so `torch.cuda.is_available()` is `True`. Reading images through `/mnt/c` is slow; copy `data/` into the WSL filesystem and pass `--data-root`.

The data audit reports skipped rows, split sizes, token-length statistics, train/test formula overlap, and the number of training formulas over the configured length limit. It writes the training-only vocabulary, a train/test duplicate CSV, and an EDA histogram figure under `results/`. `FormulaDataset` and `collate_formula_batch` in `src/data/` provide preprocessed image/token batches; `WidthBucketBatchSampler` is available to reduce width-padding waste.
## Team roles

| Role | Owner | Scope |
|---|---|---|
| Data and setup | George | loading, cleaning, tokenization, vocab, preprocessing, duplicate check, EDA figures |
| Encoder and PEs | Manvir | CNN encoder, 1D and 2D encodings, shape tests, Figure 2 |
| Decoder and training | Rahul | Transformer decoder, training loop, checkpoints, all training runs |
| Evaluation and analysis | Du | decoding, metrics, per-structure subsets, attention visualizations, results figures |

Weekly sync: Sundays 7:00–8:00 pm on Discord.

## Timeline

| Week | Dates | Milestone |
|---|---|---|
| 1 | Nov 3–9 | Data pipeline and vocab; encoder with both encodings; decoder skeleton |
| 2 | Nov 10–16 | End-to-end training on a small subset; metric code; apply proposal feedback |
| 3 | Nov 17–22 | Full training runs for both models; per-structure evaluation scripts |
| 4 | Nov 23–28 | Remaining seeds; results tables; attention visualizations |
| 5 | Nov 29–Dec 1 | Write and revise final report |

## Ethical considerations (brief)

- **Reliability for accessibility:** a dropped minus sign or a subscript turned superscript can mislead a blind reader, so we report exact match alongside BLEU and would show rendered output next to the input.
- **Dataset bias:** arXiv physics, one font (Computer Modern). We describe the system as printed, single-font and avoid broader claims.
- **Provenance:** formulas are used for non-commercial research only and are not redistributed.

## Key references

- Deng et al. 2017. *Image-to-markup generation with coarse-to-fine attention.* ICML.
- Vaswani et al. 2017. *Attention is all you need.* NeurIPS.
- Wang and Liu 2020. *Translating math formula images to LaTeX sequences using deep neural networks with sequence-level training.* IJDAR.
- Le et al. 2022. *A hybrid vision transformer approach for mathematical expression recognition.* DICTA.
- Zhao et al. 2021. *Handwritten mathematical expression recognition with bidirectionally trained transformer.* ICDAR.
- Schmitt-Koopmann et al. 2024. *MathNet: A data-centric approach for printed mathematical expression recognition.* IEEE Access.
