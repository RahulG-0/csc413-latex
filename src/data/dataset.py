"""PyTorch dataset for image-to-LaTeX formula pairs."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch.utils.data import Dataset

from src.data.preprocessing import load_preprocessed_image
from src.data.records import FormulaRecord
from src.data.vocab import Vocabulary


class FormulaDataset(Dataset[dict[str, object]]):
    def __init__(
        self,
        records: Sequence[FormulaRecord],
        vocabulary: Vocabulary,
        image_height: int = 64,
        max_formula_tokens: int | None = None,
    ) -> None:
        if max_formula_tokens is not None and max_formula_tokens < 1:
            raise ValueError("max_formula_tokens must be positive")
        self.records = [
            record
            for record in records
            if max_formula_tokens is None or len(record.tokens) <= max_formula_tokens
        ]
        self.vocabulary = vocabulary
        self.image_height = image_height

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, object]:
        record = self.records[index]
        return {
            "image": load_preprocessed_image(record.image_path, self.image_height),
            "tokens": torch.tensor(self.vocabulary.encode(record.tokens), dtype=torch.long),
            "image_id": record.image_id,
            "formula": record.formula,
        }
