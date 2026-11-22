"""Vocabulary construction and formula token encoding."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable


PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
UNK = "<unk>"
SPECIAL_TOKENS = (PAD, BOS, EOS, UNK)


@dataclass(frozen=True)
class Vocabulary:
    tokens: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(set(self.tokens)) != len(self.tokens):
            raise ValueError("Vocabulary tokens must be unique")
        missing = set(SPECIAL_TOKENS).difference(self.tokens)
        if missing:
            raise ValueError(f"Vocabulary is missing special tokens: {sorted(missing)}")

    @property
    def token_to_id(self) -> dict[str, int]:
        return {token: index for index, token in enumerate(self.tokens)}

    @property
    def pad_id(self) -> int:
        return self.token_to_id[PAD]

    @property
    def bos_id(self) -> int:
        return self.token_to_id[BOS]

    @property
    def eos_id(self) -> int:
        return self.token_to_id[EOS]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[UNK]

    def encode(self, tokens: Iterable[str], add_boundaries: bool = True) -> list[int]:
        mapping = self.token_to_id
        encoded = [mapping.get(token, self.unk_id) for token in tokens]
        if add_boundaries:
            return [self.bos_id, *encoded, self.eos_id]
        return encoded

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> list[str]:
        decoded = [self.tokens[index] for index in ids]
        if skip_special:
            special = set(SPECIAL_TOKENS)
            decoded = [token for token in decoded if token not in special]
        return decoded

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"tokens": self.tokens}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "Vocabulary":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(tuple(payload["tokens"]))


def build_vocabulary(
    formulas: Iterable[Iterable[str]],
    min_count: int = 5,
) -> Vocabulary:
    if min_count < 1:
        raise ValueError("min_count must be at least 1")
    counts: Counter[str] = Counter(token for formula in formulas for token in formula)
    words = sorted(
        (
            token
            for token, count in counts.items()
            if count >= min_count and token not in SPECIAL_TOKENS
        ),
        key=lambda token: (-counts[token], token),
    )
    return Vocabulary((*SPECIAL_TOKENS, *words))
