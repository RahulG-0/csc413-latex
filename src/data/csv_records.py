"""Loader for the Kaggle CSV mirror of IM2LaTeX-100K.

Each split CSV has two columns, ``formula`` (already whitespace-tokenized LaTeX)
and ``image`` (a PNG file name inside the image directory). Produces the same
``FormulaRecord`` objects as the original ``.lst`` loader in ``records.py``.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Mapping

from src.data.records import FormulaRecord, SplitLoadSummary, load_splits


def load_split_csv(
    csv_file: Path, image_dir: Path
) -> tuple[list[FormulaRecord], SplitLoadSummary]:
    records: list[FormulaRecord] = []
    rows = blank_formulas = missing_images = 0
    with Path(csv_file).open(newline="", encoding="utf-8") as handle:
        for row_index, row in enumerate(csv.DictReader(handle)):
            rows += 1
            formula = " ".join((row.get("formula") or "").split())
            image_id = (row.get("image") or "").strip()
            if not formula or not image_id:
                blank_formulas += 1
                continue
            image_path = Path(image_dir) / image_id
            if not image_path.is_file():
                missing_images += 1
                continue
            records.append(
                FormulaRecord(
                    image_id=image_id,
                    formula_id=row_index,
                    formula=formula,
                    tokens=tuple(formula.split()),
                    image_path=image_path,
                )
            )
    return records, SplitLoadSummary(
        rows=rows, blank_rows=0, blank_formulas=blank_formulas, missing_images=missing_images
    )


def load_all_splits(
    data_config: Mapping[str, object],
) -> tuple[dict[str, list[FormulaRecord]], dict[str, SplitLoadSummary]]:
    """Load train/validation/test records, picking the loader from ``data.format``.

    format: "lst"  -> original manifests (records.load_splits)
            "csv"  -> Kaggle CSV mirror (data.csv_splits, data.csv_image_dir)
            "auto" -> "lst" if the formulas file exists under data.root, else "csv"
    """
    fmt = str(data_config.get("format", "auto"))
    root = Path(str(data_config.get("root", "data")))
    if fmt == "auto":
        lst_formulas = root / str(data_config.get("formulas_file", "im2latex_formulas.lst"))
        fmt = "lst" if lst_formulas.is_file() else "csv"
    if fmt == "lst":
        return load_splits(data_config)
    if fmt != "csv":
        raise ValueError(f"data.format must be lst, csv or auto, got {fmt!r}")

    image_dir = root / str(data_config["csv_image_dir"])
    splits = data_config["csv_splits"]
    records: dict[str, list[FormulaRecord]] = {}
    summaries: dict[str, SplitLoadSummary] = {}
    for name, relative in splits.items():
        records[str(name)], summaries[str(name)] = load_split_csv(root / str(relative), image_dir)
    return records, summaries
