"""Train one model variant.

Examples (from the repo root):
  python scripts/train.py --pe 2d --seed 0                       # base: 2D PE, conv padding
  python scripts/train.py --pe 2d --no-conv-padding --seed 0     # 2D PE, conv layers w/o padding
  python scripts/train.py --pe 1d --seed 0                       # 1D PE, conv padding
  python scripts/train.py --pe 2d --subset 64 --epochs 30 --warmup-steps 50 --peak-lr 1e-3   # smoke test
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training import train  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--pe", choices=["1d", "2d"], required=True)
    p.add_argument("--conv-padding", action=argparse.BooleanOptionalAction, default=True,
                   help="zero-pad the 3x3 conv layers of the encoder (default: on)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--asym-pool", action="store_true", help="retain twice as many CNN grid rows")
    p.add_argument("--encoder-self-attention", action="store_true")
    p.add_argument("--init-checkpoint", type=Path, help="initialize model weights and start a new optimizer")
    p.add_argument("--checkpoint-encoder-width", type=int, default=0,
                   help="recompute CNN activations above this padded image width; 0 disables it")
    p.add_argument("--epochs", type=int, default=None, help="override train.epochs")
    p.add_argument("--batch-size", type=int, default=None, help="override train.batch_size")
    p.add_argument("--warmup-steps", type=int, default=None, help="override train.warmup_steps")
    p.add_argument("--peak-lr", type=float, default=None, help="override train.peak_lr")
    p.add_argument("--subset", type=int, default=0, help="use only the first N training formulas")
    p.add_argument("--max-steps", type=int, default=0, help="stop after N optimizer steps")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--amp", action="store_true", help="bf16 autocast (off by default)")
    p.add_argument("--device", default=None, help="e.g. cuda, cpu (default: cuda if available)")
    p.add_argument("--data-root", default=None, help="override data.root (e.g. a fast local copy)")
    p.add_argument("--resume", action="store_true", help="continue from last.pt if present")
    p.add_argument("--log-every", type=int, default=100)
    return p.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
