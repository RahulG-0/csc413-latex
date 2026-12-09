"""Greedy-decode a split with a trained checkpoint and report BLEU-4, edit distance, exact match.

Example:
  python scripts/evaluate.py --run-dir results/runs/2d_mask_seed0 --split test
Writes eval_<split>.json (metrics) and predictions_<split>.jsonl next to the checkpoint.
"""
import argparse
import json
import os
import random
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
    p.add_argument("--beam-width", type=int, help="defaults to the checkpoint preference, or greedy")
    p.add_argument("--length-penalty", type=float, help="defaults to the checkpoint preference, or 0.6")
    p.add_argument("--sample-seed", type=int)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--tag")
    p.add_argument("--width-multiple", type=int, help="override image padding width alignment")
    args = p.parse_args(argv)

    run_dir = Path(args.run_dir)
    device = get_device(args.device)
    fraction = os.environ.get("GPU_MEM_FRACTION")
    if fraction and device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(float(fraction), device)
    ckpt = torch.load(run_dir / args.checkpoint, map_location="cpu", weights_only=False)
    decoding = ckpt.get("decoding", {})
    beam_width = args.beam_width if args.beam_width is not None else decoding.get("beam_width", 1)
    length_penalty = args.length_penalty if args.length_penalty is not None else decoding.get("length_penalty", 0.6)
    cfg, train_args = ckpt["cfg"], ckpt["args"]
    output_dir = args.output_dir or run_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg["train"]["out_dir"] = str(output_dir)
    if args.data_root:
        cfg["data"]["root"] = args.data_root
    vocab = Vocabulary(tuple(ckpt["vocab_tokens"]))
    model = ImageToLatex.from_config(
        cfg, len(vocab.tokens), pad_idx=vocab.pad_id, pe=train_args["pe"],
        conv_padding=train_args.get("conv_padding"),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    del ckpt
    model.eval()

    records, _ = load_all_splits(cfg["data"])
    split_records = records[args.split]
    if args.limit:
        if args.sample_seed is None:
            split_records = split_records[:args.limit]
        else:
            split_records = random.Random(args.sample_seed).sample(split_records, min(args.limit, len(split_records)))
    # max_tokens=None: keep long test formulas (>150 tokens); they are reported separately.
    loader = make_loader(
        split_records, vocab, cfg, args.batch_size, False, 0, args.num_workers, None,
        width_multiple=args.width_multiple,
    )
    by_id = {r.image_id: r for r in split_records}

    preds, refs, ids = [], [], []
    started = time.perf_counter()
    for index, batch in enumerate(loader, start=1):
        images = batch["images"].to(device)
        mask = make_col_mask(batch["image_widths"].to(device), images.shape[-1])
        out = model.beam_decode(
            images, vocab.bos_id, vocab.eos_id, beam_width=beam_width,
            max_len=cfg["data"]["max_decode_len"], col_mask=mask, length_penalty=length_penalty,
        )
        if index % 25 == 0 or index == len(loader):
            print(f"{args.tag or args.split}: {index}/{len(loader)} batches ({time.perf_counter()-started:.0f}s)", flush=True)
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
        "checkpoint": args.checkpoint,
        "beam_width": beam_width,
        "length_penalty": length_penalty if beam_width > 1 else None,
        "n": len(refs),
        "bleu4": bleu4(preds, refs),
        "edit_distance": normalized_edit_distance(preds, refs),
        "exact_match": exact_match(preds, refs),
        "n_long": len(long_idx),
        "exact_match_long": exact_match([preds[i] for i in long_idx], [refs[i] for i in long_idx])
        if long_idx else None,
    }
    print(json.dumps(metrics, indent=2))
    tag = args.tag or (args.split if beam_width == 1 else f"{args.split}_beam{beam_width}_a{length_penalty:g}")
    (output_dir / f"eval_{tag}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with (output_dir / f"predictions_{tag}.jsonl").open("w", encoding="utf-8") as handle:
        for image_id, pred, ref in zip(ids, preds, refs):
            handle.write(json.dumps({"image": image_id, "pred": " ".join(pred), "ref": " ".join(ref)}) + "\n")
    return metrics


if __name__ == "__main__":
    main()
