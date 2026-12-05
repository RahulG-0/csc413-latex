"""Greedy-decode a split with a trained checkpoint and report BLEU-4, edit distance, exact match.

Example:
  python scripts/evaluate.py --run-dir results/runs/2d_mask_seed0 --split test
Writes eval_<split>.json (metrics) and predictions_<split>.jsonl next to the checkpoint.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from src.data.csv_records import load_all_splits  # noqa: E402
from src.data.vocab import Vocabulary  # noqa: E402
from src.eval.metrics import bleu4, exact_match, normalized_edit_distance  # noqa: E402
from src.models import ImageToLatex  # noqa: E402
from src.training import get_device, make_col_mask, make_loader  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--checkpoint", default="best.pt")
    p.add_argument("--split", default="test", choices=["train", "validation", "test"])
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--limit", type=int, default=0, help="evaluate only the first N formulas")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default=None)
    p.add_argument("--data-root", default=None)
    args = p.parse_args(argv)

    run_dir = Path(args.run_dir)
    device = get_device(args.device)
    # Same optional memory cap as training: under WSL + ROCm a full card hangs.
    fraction = os.environ.get("GPU_MEM_FRACTION")
    if fraction and device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(float(fraction))
    ckpt = torch.load(run_dir / args.checkpoint, map_location=device, weights_only=False)
    cfg, train_args = ckpt["cfg"], ckpt["args"]
    if args.data_root:
        cfg["data"]["root"] = args.data_root
    vocab = Vocabulary(tuple(ckpt["vocab_tokens"]))
    model = ImageToLatex.from_config(
        cfg, len(vocab.tokens), pad_idx=vocab.pad_id, pe=train_args["pe"],
        conv_padding=train_args.get("conv_padding", True),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    records, _ = load_all_splits(cfg["data"])
    split_records = records[args.split]
    if args.limit:
        split_records = split_records[: args.limit]
    # max_tokens=None: keep long test formulas (>150 tokens); they are reported separately.
    loader = make_loader(
        split_records, vocab, cfg, args.batch_size, False, 0, args.num_workers, None
    )
    by_id = {r.image_id: r for r in split_records}

    preds, refs, ids = [], [], []
    start = time.time()
    for index, batch in enumerate(loader, 1):
        if index % 10 == 0:
            print(f"batch {index}/{len(loader)} ({time.time() - start:.0f}s)", flush=True)
        images = batch["images"].to(device)
        mask = make_col_mask(batch["image_widths"].to(device), images.shape[-1])
        out = model.greedy_decode(
            images, vocab.bos_id, vocab.eos_id, cfg["data"]["max_decode_len"], mask
        )
        for image_id, seq in zip(batch["image_ids"], out.tolist()):
            if vocab.eos_id in seq:
                seq = seq[: seq.index(vocab.eos_id)]
            preds.append(vocab.decode(seq))
            refs.append(list(by_id[image_id].tokens))
            ids.append(image_id)

    long_idx = [i for i, r in enumerate(refs) if len(r) > cfg["data"]["max_train_len"]]
    metrics = {
        "run": run_dir.name,
        "split": args.split,
        "n": len(refs),
        "bleu4": bleu4(preds, refs),
        "edit_distance": normalized_edit_distance(preds, refs),
        "exact_match": exact_match(preds, refs),
        "n_long": len(long_idx),
        "exact_match_long": exact_match([preds[i] for i in long_idx], [refs[i] for i in long_idx])
        if long_idx else None,
    }
    print(json.dumps(metrics, indent=2))
    (run_dir / f"eval_{args.split}.json").write_text(json.dumps(metrics, indent=2))
    with (run_dir / f"predictions_{args.split}.jsonl").open("w", encoding="utf-8") as handle:
        for image_id, pred, ref in zip(ids, preds, refs):
            handle.write(json.dumps({"image": image_id, "pred": " ".join(pred), "ref": " ".join(ref)}) + "\n")


if __name__ == "__main__":
    main()
