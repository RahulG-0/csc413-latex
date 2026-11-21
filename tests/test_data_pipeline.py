from pathlib import Path

import pytest
import torch
from PIL import Image, ImageDraw

from src.data.analysis import formula_overlap_counts
from src.data.batching import WidthBucketBatchSampler, collate_formula_batch
from src.data.dataset import FormulaDataset
from src.data.inspect import audit
from src.data.preprocessing import preprocess_image
from src.data.records import FormulaRecord, load_split
from src.data.vocab import BOS, EOS, PAD, UNK, Vocabulary, build_vocabulary


def _record(image_id: str, formula: str, image_path: Path) -> FormulaRecord:
    return FormulaRecord(
        image_id=image_id,
        formula_id=0,
        formula=formula,
        tokens=tuple(formula.split()),
        image_path=image_path,
    )


def test_load_split_skips_blank_formulas_and_missing_images(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    Image.new("L", (20, 10), color=255).save(images / "present.png")
    formulas = tmp_path / "formulas.lst"
    formulas.write_text("x + y\n   \na ^ 2\n", encoding="utf-8")
    split = tmp_path / "train.lst"
    split.write_text("present 0\nmissing 2\npresent 1\n\n", encoding="utf-8")

    records, summary = load_split(split, formulas, images)

    assert [record.tokens for record in records] == [("x", "+", "y")]
    assert summary.rows == 3
    assert summary.blank_rows == 1
    assert summary.blank_formulas == 1
    assert summary.missing_images == 1


def test_load_split_rejects_bad_formula_indices(tmp_path: Path) -> None:
    formulas = tmp_path / "formulas.lst"
    formulas.write_text("x\n", encoding="utf-8")
    split = tmp_path / "train.lst"
    split.write_text("img 4\n", encoding="utf-8")

    with pytest.raises(ValueError, match="outside"):
        load_split(split, formulas, tmp_path)


def test_vocabulary_uses_min_count_and_round_trips(tmp_path: Path) -> None:
    vocabulary = build_vocabulary(
        [["x", "x", "y"], ["x", "z"]],
        min_count=2,
    )

    assert vocabulary.tokens[:4] == (PAD, BOS, EOS, UNK)
    assert vocabulary.encode(["x", "z"]) == [
        vocabulary.bos_id,
        vocabulary.token_to_id["x"],
        vocabulary.unk_id,
        vocabulary.eos_id,
    ]
    path = tmp_path / "vocab.json"
    vocabulary.save(path)
    assert Vocabulary.load(path) == vocabulary


def test_preprocessing_crops_margins_and_scales_pixels() -> None:
    image = Image.new("L", (40, 20), color=255)
    ImageDraw.Draw(image).rectangle((10, 5, 29, 14), fill=0)

    tensor = preprocess_image(image, image_height=16)

    assert tensor.shape == (1, 16, 32)
    assert tensor.dtype == torch.float32
    assert tensor.min() >= 0
    assert tensor.max() <= 1


def test_dataset_and_collate_pad_images_and_tokens(tmp_path: Path) -> None:
    image_paths = [tmp_path / "one.png", tmp_path / "two.png"]
    Image.new("L", (20, 10), color=255).save(image_paths[0])
    Image.new("L", (40, 10), color=255).save(image_paths[1])
    records = [
        _record("one", "x", image_paths[0]),
        _record("two", "x +", image_paths[1]),
    ]
    vocabulary = build_vocabulary((record.tokens for record in records), min_count=1)
    dataset = FormulaDataset(records, vocabulary, image_height=16)

    batch = collate_formula_batch([dataset[0], dataset[1]], vocabulary.pad_id)

    assert batch["images"].shape == (2, 1, 16, 64)
    assert batch["tokens"].shape == (2, 4)
    assert batch["token_lengths"].tolist() == [3, 4]
    assert batch["images"][0, :, :, 32:].eq(1).all()


def test_width_bucket_sampler_emits_each_index_once() -> None:
    sampler = WidthBucketBatchSampler(
        [30, 10, 50, 20, 40],
        batch_size=2,
        shuffle=False,
        bucket_multiplier=2,
    )

    batches = list(sampler)

    assert sorted(index for batch in batches for index in batch) == list(range(5))
    assert len(batches) == 3


def test_formula_overlap_counts_duplicate_test_rows(tmp_path: Path) -> None:
    image = tmp_path / "image.png"
    Image.new("L", (2, 2), color=255).save(image)
    splits = {
        "train": [_record("a", "x + y", image)],
        "test": [
            _record("b", "x + y", image),
            _record("c", "a = b", image),
            _record("d", "x + y", image),
        ],
    }

    assert formula_overlap_counts(splits) == {("train", "test"): 2}


def test_audit_writes_vocab_duplicate_report_and_eda(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    images = data_root / "images"
    images.mkdir(parents=True)
    Image.new("L", (20, 10), color=255).save(images / "train.png")
    Image.new("L", (24, 10), color=255).save(images / "test.png")
    (data_root / "formulas.lst").write_text("x + y\n", encoding="utf-8")
    (data_root / "train.lst").write_text("train 0\n", encoding="utf-8")
    (data_root / "validation.lst").write_text("train 0\n", encoding="utf-8")
    (data_root / "test.lst").write_text("test 0\n", encoding="utf-8")
    results = tmp_path / "results"
    config = tmp_path / "config.yaml"
    config.write_text(
        "\n".join(
            [
                f"data:",
                f"  root: {data_root.as_posix()}",
                "  formulas_file: formulas.lst",
                "  image_dir: images",
                "  splits:",
                "    train: train.lst",
                "    validation: validation.lst",
                "    test: test.lst",
                "  min_token_count: 1",
                "train:",
                f"  out_dir: {results.as_posix()}",
            ]
        ),
        encoding="utf-8",
    )

    audit(config)

    assert (results / "vocab.json").is_file()
    assert (results / "train_test_formula_duplicates.csv").read_text(
        encoding="utf-8"
    ).count("test,") == 1
    assert (results / "data_eda.png").is_file()
