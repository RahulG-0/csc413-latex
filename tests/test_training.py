import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

from src.data.csv_records import load_all_splits, load_split_csv
from src.training import lr_factor, make_col_mask, run_name, train

FORMULAS = ["x ^ { 2 }", "a _ { 1 } + b", "\\frac { a } { b }", "x + y", "z"]


def _write_png(path: Path, width: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    pixels = np.full((20, width), 255, dtype=np.uint8)
    pixels[5:15, 3 : width - 3] = rng.integers(0, 100, (10, width - 6))
    Image.fromarray(pixels).save(path)


def _make_dataset(root: Path) -> None:
    image_dir = root / "imgs"
    image_dir.mkdir(parents=True)
    for split, n in {"train": 5, "val": 3, "test": 2}.items():
        lines = ["formula,image"]
        for i in range(n):
            name = f"{split}{i}.png"
            _write_png(image_dir / name, 24 + 8 * i, seed=i)
            lines.append(f'"{FORMULAS[i % len(FORMULAS)]}",{name}')
        if split == "train":
            lines.append('"x + 1",missing.png')  # missing image is skipped
        (root / f"{split}.csv").write_text("\n".join(lines) + "\n")


def _data_cfg(root: Path) -> dict:
    return {
        "root": str(root), "format": "csv", "csv_image_dir": "imgs",
        "csv_splits": {"train": "train.csv", "validation": "val.csv", "test": "test.csv"},
    }


def test_csv_loader(tmp_path):
    _make_dataset(tmp_path)
    records, summary = load_split_csv(tmp_path / "train.csv", tmp_path / "imgs")
    assert len(records) == 5 and summary.rows == 6 and summary.missing_images == 1
    assert records[0].tokens == ("x", "^", "{", "2", "}")
    all_records, _ = load_all_splits(_data_cfg(tmp_path))
    assert {k: len(v) for k, v in all_records.items()} == {"train": 5, "validation": 3, "test": 2}


def test_lr_schedule_peaks_at_warmup():
    assert lr_factor(100, 100) == 1.0
    assert lr_factor(50, 100) == 0.5
    assert math.isclose(lr_factor(400, 100), 0.5)


def test_col_mask():
    mask = make_col_mask(torch.tensor([2, 4]), 5)
    assert mask.tolist() == [[True, True, False, False, False], [True, True, True, True, False]]


def test_run_name():
    assert run_name("2d", True, 0) == "2d_pad_seed0"
    assert run_name("2d", False, 1) == "2d_nopad_seed1"
    assert run_name("1d", True, 2) == "1d_pad_seed2"


def test_end_to_end_train_tiny(tmp_path):
    _make_dataset(tmp_path)
    out = tmp_path / "results"
    cfg = {
        "data": {**_data_cfg(tmp_path), "image_height": 40, "min_token_count": 1,
                 "max_train_len": 150, "max_decode_len": 20,
                 "vocab_path": str(out / "vocab.json")},
        "model": {"pe": "2d", "d_model": 16, "encoder_channels": [4, 8, 16],
                  "decoder_layers": 1, "num_heads": 2, "ffn_dim": 32, "dropout": 0.0},
        "train": {"epochs": 2, "batch_size": 2, "peak_lr": 1e-3, "warmup_steps": 2,
                  "seeds": [0], "out_dir": str(out)},
    }
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    for pe, conv_padding in [("2d", True), ("2d", False), ("1d", True)]:
        args = argparse.Namespace(
            config=str(cfg_path), pe=pe, conv_padding=conv_padding, seed=0, epochs=2, batch_size=2,
            warmup_steps=2, peak_lr=1e-3, subset=0, max_steps=0, num_workers=0, amp=False,
            device="cpu", data_root=None, resume=False, log_every=1000,
        )
        run_dir = train(args)
        assert (run_dir / "best.pt").is_file() and (run_dir / "last.pt").is_file()
        lines = (run_dir / "metrics.jsonl").read_text().strip().splitlines()
        assert len(lines) == 2 and "val_loss" in json.loads(lines[0])
