"""Audit configured dataset splits and create lightweight EDA outputs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml
from PIL import Image

from src.data.analysis import formula_overlap_counts, split_statistics
from src.data.records import FormulaRecord, load_splits
from src.data.vocab import build_vocabulary


def _write_duplicate_report(
    train: list[FormulaRecord],
    test: list[FormulaRecord],
    output: Path,
) -> int:
    train_formulas = {record.formula for record in train}
    duplicates = [record for record in test if record.formula in train_formulas]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("image_id", "formula"))
        writer.writerows((record.image_id, record.formula) for record in duplicates)
    return len(duplicates)


def _write_eda(
    splits: dict[str, list[FormulaRecord]],
    output: Path,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for split_name, records in splits.items():
        token_lengths = [len(record.tokens) for record in records]
        image_widths = []
        for record in records:
            with Image.open(record.image_path) as image:
                image_widths.append(image.width)
        axes[0].hist(token_lengths, bins=40, alpha=0.5, label=split_name)
        axes[1].hist(image_widths, bins=40, alpha=0.5, label=split_name)
    axes[0].set(title="Formula token lengths", xlabel="Whitespace tokens", ylabel="Count")
    axes[1].set(title="Image widths", xlabel="Pixels", ylabel="Count")
    for axis in axes:
        axis.legend()
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160)
    plt.close(figure)


def audit(config_path: Path) -> None:
    config: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data_config = config.get("data", {})
    splits, load_summaries = load_splits(data_config)

    train = splits.get("train")
    if train is None:
        raise ValueError("The configured data.splits must include a 'train' split")
    output_dir = Path(str(config.get("train", {}).get("out_dir", "results")))
    minimum_count = int(data_config.get("min_token_count", 5))
    vocabulary = build_vocabulary(
        (record.tokens for record in train),
        min_count=minimum_count,
    )
    vocabulary_path = Path(str(data_config.get("vocab_path", output_dir / "vocab.json")))
    vocabulary.save(vocabulary_path)

    print("Split audit:")
    stats = split_statistics(splits)
    for split_name, values in stats.items():
        summary = load_summaries[split_name]
        print(
            f"  {split_name}: {values['examples']} usable / {summary.rows} rows; "
            f"{summary.blank_rows} blank rows, "
            f"{summary.blank_formulas} blank formulas, "
            f"{summary.missing_images} missing images; "
            f"{values['unique_formulas']} unique formulas; "
            f"mean tokens={values['mean_tokens']:.1f}, "
            f"max tokens={values['max_tokens']}"
        )
    print(f"Training vocabulary: {len(vocabulary.tokens)} tokens -> {vocabulary_path}")
    print(f"Formula overlaps: {formula_overlap_counts(splits)}")

    test = splits.get("test")
    if test is not None:
        duplicates_path = output_dir / "train_test_formula_duplicates.csv"
        count = _write_duplicate_report(train, test, duplicates_path)
        print(f"Train/test duplicate test rows: {count} -> {duplicates_path}")

    max_train_len = int(data_config.get("max_train_len", 150))
    long_train = sum(len(record.tokens) > max_train_len for record in train)
    print(f"Training rows longer than {max_train_len} tokens: {long_train}")

    eda_path = Path(str(data_config.get("eda_path", output_dir / "data_eda.png")))
    _write_eda(splits, eda_path)
    print(f"EDA figure: {eda_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    arguments = parser.parse_args()
    audit(arguments.config)


if __name__ == "__main__":
    main()
