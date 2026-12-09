"""Shared training utilities and the training loop for the 1D/2D PE ablation.

Run variants (only these differ between runs; everything else comes from the config):
  --pe 2d                      2D positional encoding, conv padding on   (base model)
  --pe 2d --no-conv-padding    2D positional encoding, conv layers without padding
  --pe 1d                      1D positional encoding, conv padding on
Padded image columns are always masked out of cross-attention.
"""

from __future__ import annotations

import json
import hashlib
import math
import os
import random
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import DataLoader

from src.data import FormulaDataset, WidthBucketBatchSampler, collate_formula_batch
from src.data.csv_records import load_all_splits
from src.data.vocab import Vocabulary, build_vocabulary
from src.models import ImageToLatex


# ----------------------------------------------------------------------------- helpers
def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_name(pe: str, conv_padding: bool, seed: int) -> str:
    return f"{pe}_{'pad' if conv_padding else 'nopad'}_seed{seed}"


def lr_factor(step: int, warmup: int) -> float:
    """Linear warm-up, then inverse-square-root decay. Peaks at 1.0 when step == warmup."""
    step = max(step, 1)
    return min(step / warmup, math.sqrt(warmup / step))


def make_col_mask(widths: torch.Tensor, max_width: int) -> torch.Tensor:
    """(B,) real widths -> (B, max_width) bool, True for real (non-padded) columns."""
    return torch.arange(max_width, device=widths.device)[None, :] < widths[:, None]


def get_vocab(cfg: dict, train_records) -> Vocabulary:
    """Load the shared vocabulary, or build it from the full training split and save it."""
    path = Path(cfg["data"]["vocab_path"])
    if path.is_file():
        return Vocabulary.load(path)
    vocab = build_vocabulary(
        (record.tokens for record in train_records), cfg["data"]["min_token_count"]
    )
    vocab.save(path)
    return vocab


def estimate_widths(dataset: FormulaDataset, cache_path: Path) -> list[int]:
    """Approximate post-resize widths from image headers (cached) for width bucketing.

    Uses the raw image aspect ratio, so it ignores margin cropping. Good enough to group
    similar widths; the real width is measured when the batch is built.
    """
    cache: dict[str, int] = {}
    if cache_path.is_file():
        cache = json.loads(cache_path.read_text())
    height = dataset.image_height
    dirty = False
    widths = []
    for record in dataset.records:
        width = cache.get(record.image_id)
        if width is None:
            with Image.open(record.image_path) as image:
                width = max(1, round(image.width * height / image.height))
            cache[record.image_id] = width
            dirty = True
        widths.append(width)
    if dirty:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache))
    return widths


def make_loader(
    records,
    vocab: Vocabulary,
    cfg: dict,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int,
    max_tokens: int | None,
    *,
    width_multiple: int | None = None,
) -> DataLoader:
    if width_multiple is None:
        width_multiple = cfg["data"].get("pad_width_multiple", 1)
    dataset = FormulaDataset(
        records, vocab, image_height=cfg["data"]["image_height"], max_formula_tokens=max_tokens
    )
    cache = Path(cfg["train"]["out_dir"]) / "widths_cache.json"
    widths = estimate_widths(dataset, cache)
    sampler = WidthBucketBatchSampler(widths, batch_size, shuffle=shuffle, seed=seed)
    return DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=partial(
            collate_formula_batch,
            pad_id=vocab.pad_id,
            width_multiple=width_multiple,
        ),
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
    )


def forward_batch(model, batch, device, pad_id: int, amp: bool):
    """Teacher-forced pass. Returns (loss_sum, n_correct, n_tokens)."""
    images = batch["images"].to(device, non_blocking=True)
    tokens = batch["tokens"].to(device, non_blocking=True)
    mask = make_col_mask(batch["image_widths"].to(device), images.shape[-1])
    inputs, targets = tokens[:, :-1], tokens[:, 1:]
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
        logits = model(images, inputs, mask)
    logits = logits.float()
    loss_sum = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
        ignore_index=pad_id, reduction="sum",
    )
    valid = targets != pad_id
    correct = ((logits.argmax(-1) == targets) & valid).sum()
    return loss_sum, correct, valid.sum()


@torch.no_grad()
def validate(model, loader, device, pad_id, amp):
    model.eval()
    total_loss = total_correct = total_tokens = 0.0
    for batch in loader:
        loss_sum, correct, n = forward_batch(model, batch, device, pad_id, amp)
        total_loss += loss_sum.item()
        total_correct += correct.item()
        total_tokens += n.item()
    model.train()
    return total_loss / total_tokens, total_correct / total_tokens


def save_checkpoint(path: Path, model, optimizer, scheduler, epoch, best_val, cfg, args, vocab):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "best_val": best_val,
            "cfg": cfg,
            "args": {key: str(value) if isinstance(value, Path) else value
                     for key, value in vars(args).items()},
            "vocab_tokens": list(vocab.tokens),
        },
        path,
    )


# ----------------------------------------------------------------------------- main loop
def train(args) -> Path:
    cfg = load_config(args.config)
    model_cfg = cfg["model"]
    if getattr(args, "asym_pool", False):
        model_cfg["pool_sizes"] = [[2, 2], [2, 2], [1, 2]]
        model_cfg["attention_row_pool"] = 2
    if getattr(args, "encoder_self_attention", False):
        model_cfg["encoder_self_attention"] = True
    init_checkpoint = getattr(args, "init_checkpoint", None)
    checkpoint_width = getattr(args, "checkpoint_encoder_width", 0)
    if checkpoint_width < 0:
        raise ValueError("checkpoint encoder width must be nonnegative")
    if args.data_root:
        cfg["data"]["root"] = args.data_root
    tcfg = cfg["train"]
    epochs = args.epochs or tcfg["epochs"]
    batch_size = args.batch_size or tcfg["batch_size"]
    warmup = args.warmup_steps or tcfg["warmup_steps"]
    peak_lr = args.peak_lr or tcfg["peak_lr"]
    device = get_device(args.device)
    # Optional cap (e.g. 0.75) on PyTorch's share of GPU memory. Under WSL + ROCm a full
    # card hangs instead of raising, so the allocator must release its cache well before that.
    fraction = os.environ.get("GPU_MEM_FRACTION")
    if fraction and device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(float(fraction))
    set_seed(args.seed)

    records, summaries = load_all_splits(cfg["data"])
    print({name: len(r) for name, r in records.items()}, flush=True)
    vocab = get_vocab(cfg, records["train"])  # always from the FULL train split
    train_records, val_records = records["train"], records["validation"]
    if args.subset:
        train_records = train_records[: args.subset]
        val_records = val_records[: max(args.subset // 4, batch_size)]

    train_loader = make_loader(
        train_records, vocab, cfg, batch_size, True, args.seed,
        args.num_workers, cfg["data"]["max_train_len"],
    )
    val_loader = make_loader(
        val_records, vocab, cfg, batch_size, False, args.seed,
        args.num_workers, cfg["data"]["max_train_len"],
        width_multiple=1 if init_checkpoint else None,
    )
    # Keep DataLoader's worker seeds separate from model dropout during fine-tuning.
    if init_checkpoint:
        train_loader.generator = torch.Generator().manual_seed(args.seed + 1000)
        val_loader.generator = torch.Generator().manual_seed(args.seed + 2000)

    model = ImageToLatex.from_config(
        cfg, len(vocab.tokens), pad_idx=vocab.pad_id, pe=args.pe,
        conv_padding=args.conv_padding,
    )
    if init_checkpoint and not args.resume:
        source = torch.load(init_checkpoint, map_location="cpu", weights_only=False)
        if tuple(source["vocab_tokens"]) != vocab.tokens:
            raise ValueError("Initial checkpoint vocabulary does not match the training vocabulary")
        if "dataset_signature" in source:
            split_contents = {name: [(row.image_id, row.formula) for row in records[name]]
                              for name in ("train", "validation")}
            fingerprint = hashlib.sha256(json.dumps(split_contents, ensure_ascii=False).encode()).hexdigest()
            if fingerprint != source["dataset_signature"]:
                raise ValueError("Initial checkpoint training/validation data does not match")
        model.load_state_dict(source["model"], strict=True)
        del source
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=peak_lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_factor(s, warmup))

    name = run_name(args.pe, args.conv_padding, args.seed)
    if model_cfg.get("pool_sizes"):
        name += "_pool" + "-".join(f"{h}x{w}" for h, w in model_cfg["pool_sizes"])
    if model_cfg.get("encoder_self_attention"):
        name += "_encsa"
    if init_checkpoint:
        name += "_warm"
    run_dir = Path(tcfg["out_dir"]) / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)

    start_epoch, best_val = 0, float("inf")
    last_path = run_dir / "last.pt"
    if args.resume and init_checkpoint and not last_path.is_file():
        raise FileNotFoundError(f"No checkpoint to resume at {last_path}")
    if args.resume and last_path.is_file():
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch, best_val = ckpt["epoch"] + 1, ckpt["best_val"]
        print(f"resumed from epoch {start_epoch}", flush=True)
    (run_dir / "config.json").write_text(json.dumps({"cfg": cfg, "args": vars(args)}, default=str, indent=2))

    print(
        f"run={name} device={device} params={n_params:,} vocab={len(vocab.tokens)} "
        f"train={len(train_loader.dataset)} val={len(val_loader.dataset)} "
        f"batches/epoch={len(train_loader)} warmup={warmup} peak_lr={peak_lr}",
        flush=True,
    )

    step = start_epoch * len(train_loader)
    model.train()
    for epoch in range(start_epoch, epochs):
        if init_checkpoint:
            train_loader.batch_sampler.epoch = epoch
        t0 = time.time()
        run_loss = run_tokens = 0.0
        for batch in train_loader:
            model.encoder.checkpoint_blocks = 0 < checkpoint_width <= batch["images"].size(-1)
            loss_sum, _, n_tok = forward_batch(
                model, batch, device, vocab.pad_id, args.amp
            )
            loss = loss_sum / n_tok
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.get("grad_clip", 1.0))
            optimizer.step()
            scheduler.step()
            step += 1
            run_loss += loss_sum.item()
            run_tokens += n_tok.item()
            if step % args.log_every == 0:
                print(
                    f"epoch {epoch + 1} step {step} loss {loss.item():.4f} "
                    f"lr {scheduler.get_last_lr()[0]:.2e}",
                    flush=True,
                )
            if args.max_steps and step >= args.max_steps:
                break
        val_loss, val_acc = validate(model, val_loader, device, vocab.pad_id, args.amp)
        record = {
            "epoch": epoch + 1,
            "train_loss": run_loss / max(run_tokens, 1),
            "val_loss": val_loss,
            "val_token_acc": val_acc,
            "lr": scheduler.get_last_lr()[0],
            "seconds": round(time.time() - t0, 1),
        }
        print(json.dumps(record), flush=True)
        with (run_dir / "metrics.jsonl").open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint(
                run_dir / "best.pt", model, optimizer, scheduler, epoch, best_val, cfg, args, vocab
            )
        save_checkpoint(last_path, model, optimizer, scheduler, epoch, best_val, cfg, args, vocab)
        if args.max_steps and step >= args.max_steps:
            break
    print(f"done. best val loss {best_val:.4f}. checkpoints in {run_dir}", flush=True)
    return run_dir
