"""Choose architecture and decoding on validation, then evaluate the winner on test."""
import argparse
import json
from pathlib import Path

import evaluate
from src.eval.checkpoint import export_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-checkpoint", type=Path, required=True)
    parser.add_argument("--combined-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--device")
    parser.add_argument("--validation-limit", type=int, default=768)
    parser.add_argument("--test-limit", type=int, default=0, help="for a smoke test only")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    common = ["--output-dir", str(args.output_dir), "--num-workers", "0", "--batch-size", "8",
              "--width-multiple", "1"]
    if args.data_root:
        common += ["--data-root", args.data_root]
    if args.device:
        common += ["--device", args.device]
    paths = {"parent": args.parent_checkpoint, "combined": args.combined_checkpoint}
    candidates = []
    for name, path in paths.items():
        for beam in (1, 4):
            metrics = evaluate.main(common + ["--run-dir", str(path.parent), "--checkpoint", path.name,
                                             "--split", "validation", "--limit", str(args.validation_limit),
                                             "--sample-seed", "413", "--beam-width", str(beam),
                                             "--tag", f"validation_{name}_beam{beam}"])
            candidates.append({"model": name, **metrics})
    winner = max(candidates, key=lambda row: (row["exact_match"], -row["edit_distance"], -row["beam_width"]))
    checkpoint = paths[winner["model"]]
    test = evaluate.main(common + ["--run-dir", str(checkpoint.parent), "--checkpoint", checkpoint.name,
                                  "--split", "test", "--limit", str(args.test_limit),
                                  "--beam-width", str(winner["beam_width"]), "--tag", "test_selected"])
    summary = {"validation_sample_seed": 413, "candidates": candidates, "selected": winner, "test": test}
    (args.output_dir / "final_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if not args.test_limit:
        decoding = {"beam_width": winner["beam_width"]}
        if winner["length_penalty"] is not None:
            decoding["length_penalty"] = winner["length_penalty"]
        export_checkpoint(checkpoint, args.output_dir / "submission.pt", decoding)


if __name__ == "__main__":
    main()
