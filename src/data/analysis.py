"""Dataset integrity checks and summary statistics."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence

from PIL import Image

from src.data.records import FormulaRecord


def formula_overlap_counts(
    splits: Mapping[str, Sequence[FormulaRecord]],
) -> dict[tuple[str, str], int]:
    """Count formulas in each later split also present in each earlier split."""
    names = list(splits)
    overlaps: dict[tuple[str, str], int] = {}
    for first_index, first_name in enumerate(names):
        first_formulas = {record.formula for record in splits[first_name]}
        for second_name in names[first_index + 1 :]:
            overlaps[(first_name, second_name)] = sum(
                record.formula in first_formulas for record in splits[second_name]
            )
    return overlaps


def split_statistics(
    splits: Mapping[str, Sequence[FormulaRecord]],
) -> dict[str, dict[str, float | int]]:
    stats: dict[str, dict[str, float | int]] = {}
    for split_name, records in splits.items():
        token_lengths = [len(record.tokens) for record in records]
        image_widths = []
        for record in records:
            with Image.open(record.image_path) as image:
                image_widths.append(image.width)
        stats[split_name] = {
            "examples": len(records),
            "unique_formulas": len({record.formula for record in records}),
            "mean_tokens": (
                sum(token_lengths) / len(token_lengths) if token_lengths else 0.0
            ),
            "max_tokens": max(token_lengths, default=0),
            "mean_image_width_px": (
                sum(image_widths) / len(image_widths) if image_widths else 0.0
            ),
        }
    return stats


def token_counts(records: Sequence[FormulaRecord]) -> Counter[str]:
    return Counter(token for record in records for token in record.tokens)
