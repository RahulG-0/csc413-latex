"""Token-level metrics for image-to-LaTeX evaluation. Starting point for the eval role."""
from __future__ import annotations

from collections.abc import Sequence

import editdistance
from nltk.translate.bleu_score import corpus_bleu


def exact_match(preds: Sequence[Sequence[str]], refs: Sequence[Sequence[str]]) -> float:
    return sum(list(p) == list(r) for p, r in zip(preds, refs)) / max(len(refs), 1)


def normalized_edit_distance(preds: Sequence[Sequence[str]], refs: Sequence[Sequence[str]]) -> float:
    """Mean over formulas of token edit distance / reference length."""
    dists = [editdistance.eval(list(p), list(r)) / max(len(r), 1) for p, r in zip(preds, refs)]
    return sum(dists) / max(len(dists), 1)


def bleu4(preds: Sequence[Sequence[str]], refs: Sequence[Sequence[str]]) -> float:
    """Corpus BLEU-4 over tokens, on a 0-100 scale."""
    return 100.0 * corpus_bleu([[list(r)] for r in refs], [list(p) for p in preds])
