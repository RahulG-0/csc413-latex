"""Reading and validating the IM2LaTeX split manifests."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


@dataclass(frozen=True)
class FormulaRecord:
    image_id: str
    formula_id: int
    formula: str
    tokens: tuple[str, ...]
    image_path: Path


@dataclass(frozen=True)
class SplitLoadSummary:
    rows: int = 0
    blank_rows: int = 0
    blank_formulas: int = 0
    missing_images: int = 0


def _resolve_image(image_dir: Path, image_id: str) -> Path | None:
    image_path = Path(image_id)
    candidates = [image_dir / image_path]
    if not image_path.suffix:
        candidates.extend(
            image_dir / (image_id + suffix)
            for suffix in (".png", ".jpg", ".jpeg", ".bmp")
        )
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def load_split(
    split_file: Path,
    formulas_file: Path,
    image_dir: Path,
) -> tuple[list[FormulaRecord], SplitLoadSummary]:
    """Load a split whose non-empty rows are ``image_id formula_line_index``."""
    formulas = formulas_file.read_text(encoding="utf-8").splitlines()
    records: list[FormulaRecord] = []
    rows = blank_rows = blank_formulas = missing_images = 0

    with split_file.open(encoding="utf-8") as split:
        for line_number, raw_line in enumerate(split, start=1):
            line = raw_line.strip()
            if not line:
                blank_rows += 1
                continue
            rows += 1
            fields = line.split()
            if len(fields) != 2:
                raise ValueError(
                    f"{split_file}:{line_number}: expected image_id and "
                    f"formula_line_index, found {len(fields)} fields"
                )
            image_id, raw_formula_id = fields
            try:
                formula_id = int(raw_formula_id)
            except ValueError as error:
                raise ValueError(
                    f"{split_file}:{line_number}: formula index must be an integer"
                ) from error
            if formula_id < 0 or formula_id >= len(formulas):
                raise ValueError(
                    f"{split_file}:{line_number}: formula index {formula_id} "
                    f"is outside [0, {len(formulas)})"
                )

            raw_formula = formulas[formula_id].strip()
            if not raw_formula:
                blank_formulas += 1
                continue
            formula = " ".join(raw_formula.split())
            image_path = _resolve_image(image_dir, image_id)
            if image_path is None:
                missing_images += 1
                continue
            records.append(
                FormulaRecord(
                    image_id=image_id,
                    formula_id=formula_id,
                    formula=formula,
                    tokens=tuple(formula.split()),
                    image_path=image_path,
                )
            )

    summary = SplitLoadSummary(
        rows=rows,
        blank_rows=blank_rows,
        blank_formulas=blank_formulas,
        missing_images=missing_images,
    )
    return records, summary


def load_splits(
    data_config: Mapping[str, object],
) -> tuple[dict[str, list[FormulaRecord]], dict[str, SplitLoadSummary]]:
    """Load all configured splits relative to the configured data root."""
    root = Path(str(data_config.get("root", "data")))
    formulas_file = root / str(data_config.get("formulas_file", "im2latex_formulas.lst"))
    image_dir = root / str(data_config.get("image_dir", "images"))
    configured_splits = data_config.get(
        "splits",
        {
            "train": "im2latex_train.lst",
            "validation": "im2latex_validate.lst",
            "test": "im2latex_test.lst",
        },
    )
    if not isinstance(configured_splits, Mapping):
        raise TypeError("data.splits must map split names to manifest paths")

    records: dict[str, list[FormulaRecord]] = {}
    summaries: dict[str, SplitLoadSummary] = {}
    for split_name, relative_path in configured_splits.items():
        split_file = root / str(relative_path)
        records[str(split_name)], summaries[str(split_name)] = load_split(
            split_file, formulas_file, image_dir
        )
    return records, summaries
