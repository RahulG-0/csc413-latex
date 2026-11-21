# Does Layout Matter? Isolating the Effect of 2D Positional Encoding on Image-to-LaTeX Recognition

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
src/data/        loading, tokenization, vocab, image preprocessing, batching   (George)
src/models/      CNN encoder, positional encodings, Transformer decoder        (Manvir, Rahul)
src/eval/        decoding, metrics, per-structure subsets, visualizations      (Du)
scripts/         train / evaluate entry points
tests/           shape and sanity tests
data/            dataset goes here (git-ignored)
results/         logs, checkpoints, tables, figures (git-ignored except .gitkeep)
```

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

### Run

```bash
python -m pytest tests                                   # sanity tests
python -m src.data.inspect --config configs/config.yaml  # audit, vocab, duplicates, EDA
python scripts/train.py --config configs/config.yaml --pe 2d --seed 0
python scripts/train.py --config configs/config.yaml --pe 1d --seed 0
python scripts/evaluate.py --config configs/config.yaml --pe 2d --seed 0
```

The data audit reports skipped rows, split sizes, token-length statistics, train/test formula overlap, and the number of training formulas over the configured length limit. It writes the training-only vocabulary, a train/test duplicate CSV, and an EDA histogram figure under `results/`. `FormulaDataset` and `collate_formula_batch` in `src/data/` provide preprocessed image/token batches; `WidthBucketBatchSampler` is available to reduce width-padding waste. (`scripts/train.py` and `scripts/evaluate.py` are still planned entry points.)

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
