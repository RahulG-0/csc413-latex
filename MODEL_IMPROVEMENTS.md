# Improving the Image-to-LaTeX Model

## 1. Starting point

Our project asks whether **2D positional encoding improves formula recognition
compared with 1D positional encoding**, with the rest of the model held fixed.
The proposed system uses a CNN encoder and Transformer decoder on IM2LaTeX-100K.

The [README](README.md) describes the model and training plan. The repository
currently has a data pipeline; the model and training components are still
planned.

**Important distinction:** We can strengthen the core experiment without
changing its research question. Larger architectural changes are best treated
as separate follow-up experiments, not folded into the 2D model alone.

## 2. Most useful improvements for the current project

### A. Make padding and positional encoding consistent

Images have different widths, so the data pipeline pads them within a batch. We
should ensure the decoder cannot attend to padded image regions and that a
formula's positional encoding does not accidentally change depending on which
other images are in its batch.

This matters especially for the 1D baseline: its flattened position is
`k = row * width + column`. If `width` is the batch-padded width, the same
image can receive different position indices in different batches.

Suggested checks:

- Track each image's valid width through the CNN and mask padded feature
  positions during cross-attention.
- Compare predictions for the same image alone and alongside a wider image.
- Define and document how flattened 1D positions are assigned for variable-width
  images; test that implementation carefully.
- Apply equivalent masking and preprocessing to both models.

These checks help prevent batching artifacts from being mistaken for a
positional-encoding effect.

### B. Measure the impact of unknown tokens and long formulas

Our vocabulary maps training tokens occurring fewer than five times to `<unk>`,
and the configuration sets a training length limit of 150 tokens. These choices
may disproportionately affect complex formulas.

Suggested analysis:

1. Report the percentage of validation and test formulas containing at least
   one out-of-vocabulary token.
2. Report how many training examples are excluded by the length limit.
3. Break down exact match by formula length and by presence of unknown tokens.
4. Calculate exact match against the original reference tokens, not only a
   reference where rare tokens have been replaced with `<unk>`. Otherwise, a
   prediction containing `<unk>` could appear correct even though the original
   LaTeX cannot be recovered.

If unknown tokens are a major issue, compare a lower frequency threshold or a
more expressive tokenizer in a separate experiment. Use the same vocabulary and
tokenization for both PE variants.

### C. Add visual and structural evaluation

Exact token match is useful, but different LaTeX strings can sometimes produce
visually similar formulas. Conversely, a small token difference can change the
meaning substantially, such as a missing minus sign or `x^2` becoming `x_2`.

Suggested evaluation:

- Keep exact match, BLEU-4, and token edit distance.
- Report errors by fraction, subscript, superscript, array, and formula length.
- Where feasible, render predictions and references, reporting render success
  rate and visual similarity separately.
- Manually inspect examples where 1D and 2D disagree, especially on vertical
  structures.

Rendering complements token accuracy; it is not proof of mathematical
equivalence. Report invalid LaTeX as a failure rather than dropping it.

### D. Make the comparison statistically informative

Use the planned three seeds for both variants and report:

- Each seed's score and the mean and standard deviation.
- The per-seed difference between 2D and 1D.
- The number of examples in each structural subset.
- A paired bootstrap confidence interval for the test-set difference, using the
  same examples for both models.

Choose checkpoints and decoding settings on validation, then use the test set
for the final comparison. Because structural subsets can overlap, report how
they are defined.

## 3. Ideas from other papers

### A. Coverage attention: reduce missed or repeated content

**Paper:** Le et al.,
[*A Hybrid Vision Transformer Approach for Mathematical Expression Recognition*](https://arxiv.org/abs/2603.07929),
DICTA 2022; arXiv version posted in 2026.

The authors combine a hybrid vision Transformer with 2D positional encoding and
a coverage attention decoder. Coverage tracks attention history to help address
under-parsing and over-parsing: missing parts of an image or repeatedly
attending to them.

**Possible adaptation:** After finishing the main 1D-vs-2D study, investigate a
coverage mechanism or coverage-related penalty for the decoder.

**What to measure:**

- Repeated or omitted tokens.
- Performance on long expressions.
- Attention visualizations for fractions and arrays.

**Caution:** Their model changes several components together, so its reported
performance does not isolate the effect of 2D PE. Adding coverage only to our
2D model would similarly confound our main comparison.

**Effort:** Medium to high.

### B. Coarse-to-fine attention: focus on relevant image regions

**Paper:** Deng et al.,
[*Image-to-Markup Generation with Coarse-to-Fine Attention*](https://arxiv.org/abs/1609.04938),
ICML 2017.

This foundational image-to-LaTeX paper uses attention to map image features to
markup. Its coarse-to-fine mechanism first selects a support region, then applies
attention within it to reduce attention computation.

**Possible adaptation:** If wide images make cross-attention slow, experiment
with a coarse-to-fine or local attention approach.

**What to measure:**

- Accuracy and inference time, particularly on wide formulas.
- Whether narrow attention misses distant but structurally related symbols.

**Caution:** This is mainly an efficiency-oriented idea, not a guaranteed
accuracy improvement. It also changes the model, so it belongs in a follow-up
ablation.

**Effort:** High.

### C. Improve visual features and test real-world robustness

**Paper:** Wang et al.,
[*UniMERNet: A Universal Network for Real-World Mathematical Expression Recognition*](https://arxiv.org/abs/2404.15254),
2024.

UniMERNet emphasizes detailed visual features and local context. The paper also
introduces a larger and more diverse dataset, motivated by the gap between clean
rendered formulas and real-world inputs.

**Possible adaptations:**

- Test a higher input resolution or less aggressive downsampling, so tiny
  superscripts and fraction bars retain more detail.
- Evaluate on a separate, more diverse dataset to understand generalization.
- Later, investigate a stronger visual encoder or pretraining.

**What to measure:**

- Accuracy on small symbols and densely nested formulas.
- GPU memory and inference speed.
- In-domain versus external-data performance.

**Caution:** Changing image resolution, encoder architecture, or training data
can alter results substantially. Keep those settings identical between PE
variants, or run them as separate experiments. Check dataset licenses and
possible overlap before using external data.

**Effort:** Medium for resolution tests; high for new encoders or datasets.

### D. Model LaTeX structure more explicitly

**Paper:** Zhu et al.,
[*TAMER: Tree-Aware Transformer for Handwritten Mathematical Expression Recognition*](https://arxiv.org/abs/2408.08578),
AAAI 2025.

TAMER combines sequence prediction with a tree-aware objective and uses
structural scoring during inference. Its motivation is that mathematical
expressions have nested structure that a plain token sequence does not fully
capture.

**Possible adaptations:**

- Start small: measure balanced braces and LaTeX render success.
- Experiment with syntax-aware decoding or reranking.
- As a larger project, add an auxiliary tree-prediction task.

**What to measure:**

- Syntax validity and render success.
- Exact match on nested fractions and arrays.
- Cases where syntax constraints reject a valid expression.

**Caution:** TAMER evaluates handwritten expressions, whereas our dataset
contains printed formulas. Its results do not directly establish a gain for our
setting. Building a full LaTeX grammar is also nontrivial.

**Effort:** Low for basic validity checks; high for tree-aware training.

### E. Use bidirectional decoding as a follow-up

**Paper:** Zhao et al.,
[*Handwritten Mathematical Expression Recognition with Bidirectionally Trained Transformer*](https://arxiv.org/abs/2105.02412),
ICDAR 2021.

The authors train a Transformer using both decoding directions to make use of
bidirectional language modeling.

**Possible adaptation:** Train or score sequences in both directions and
compare against our left-to-right decoder.

**What to measure:** Exact match, long-formula performance, training cost, and
inference latency.

**Caution:** This paper focuses on handwritten formulas, and bidirectional
training changes the decoder and training procedure. It should not be mixed into
only one side of the main ablation.

**Effort:** High.

## 4. Recommended order

| Priority | Action | Purpose | Scope |
|---|---|---|---|
| 1 | Implement and test the planned CNN-Transformer baseline | Establish a working comparison | Core project |
| 2 | Verify padding masks and batch-independent positions | Avoid misleading PE results | Core project |
| 3 | Audit unknown tokens, length filtering, and split overlap | Understand data limitations | Core project |
| 4 | Run both PE variants across seeds and analyze structural subsets | Answer the research question | Core project |
| 5 | Add render-success and visual-error analysis | Better understand prediction quality | Core project |
| 6 | Try beam search, tuning it on validation for both variants | Test a practical decoding improvement | Separate comparison |
| 7 | Explore coverage attention, stronger encoders, or tree-aware methods | Potential larger model improvements | Follow-up research |

## 5. Bottom line

For the final project, the strongest improvement is likely a reliable,
well-analyzed experiment rather than a more complicated architecture. Once the
1D-versus-2D result is established, coverage attention and better visual
features are promising next experiments. Tree-aware decoding is especially
interesting for nested formulas but would require considerably more work.
