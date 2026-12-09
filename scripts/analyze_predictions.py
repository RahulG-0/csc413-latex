"""Structure, duplicate and error analysis of saved test predictions (the report's tables).

Several --runs are averaged, e.g. the three 1D seeds:

    python scripts/analyze_predictions.py --data-root data \
        --runs results/runs/1d_pad_seed0 results/runs/1d_pad_seed1 results/runs/1d_pad_seed2

Each run folder needs predictions_test.jsonl (written by scripts/evaluate.py).
"""
import argparse
import csv
import json
from pathlib import Path

SPACING = {"\\,", "\\;", "\\:", "\\!", "\\ ", "~", "\\quad", "\\qquad"}
BRACES = {"{", "}"}


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def groups_of(ref, train_formulas):
    names = ["all"]
    kinds = []
    if "\\frac" in ref:
        kinds.append("fraction")
    if "^" in ref or "_" in ref:
        kinds.append("sub/superscript")
    if "\\begin{array}" in ref or ("\\begin" in ref and "array" in "".join(ref)):
        kinds.append("array")
    names += kinds or ["none of these"]
    count = ref.count("^") + ref.count("_") + ref.count("\\frac")
    names.append("count 0" if count == 0 else "count 1-3" if count <= 3
                 else "count 4-7" if count <= 7 else "count 8+")
    names.append("in train" if " ".join(ref) in train_formulas else "not in train")
    return names


def analyze(run, train_formulas):
    with open(run / "predictions_test.jsonl", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    groups, quarters = {}, [0, 0, 0, 0]
    totals = dict.fromkeys(["exact", "<=1 edit", "<=2 edits", "<=5 edits",
                            "ignoring spacing", "ignoring braces"], 0)
    for row in rows:
        pred, ref = row["pred"].split(), row["ref"].split()
        dist = edit_distance(pred, ref)
        for name in groups_of(ref, train_formulas):
            groups.setdefault(name, []).append((dist == 0, dist / max(1, len(ref))))
        totals["exact"] += dist == 0
        for k, key in ((1, "<=1 edit"), (2, "<=2 edits"), (5, "<=5 edits")):
            totals[key] += dist <= k
        for skip, key in ((SPACING, "ignoring spacing"), (BRACES, "ignoring braces")):
            totals[key] += [t for t in pred if t not in skip] == [t for t in ref if t not in skip]
        if dist:
            first = next((i for i, (p, r) in enumerate(zip(pred, ref)) if p != r),
                         min(len(pred), len(ref)))
            quarters[min(3, int(4 * first / max(1, len(ref))))] += 1
    n, wrong = len(rows), sum(quarters)
    stats = {name: (len(v), 100 * sum(e for e, _ in v) / len(v), sum(d for _, d in v) / len(v))
             for name, v in groups.items()}
    errors = {key: 100 * value / n for key, value in totals.items()}
    errors.update({f"first error in quarter {i + 1} (% of wrong)": 100 * q / max(1, wrong)
                   for i, q in enumerate(quarters)})
    return stats, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    args = parser.parse_args()
    csv.field_size_limit(10**9)
    with open(args.data_root / "im2latex_train.csv", newline="", encoding="utf-8") as handle:
        train = {" ".join(r["formula"].split()) for r in csv.DictReader(handle)}
    results = [analyze(run, train) for run in args.runs]
    k = len(results)
    print(f"{'group':<18}{'formulas':>9}{'exact %':>10}{'edit dist':>11}")
    for name, (count, _, _) in results[0][0].items():
        exact = sum(r[0][name][1] for r in results) / k
        dist = sum(r[0][name][2] for r in results) / k
        print(f"{name:<18}{count:>9}{exact:>10.2f}{dist:>11.3f}")
    print()
    for key in results[0][1]:
        print(f"{key:<44}{sum(r[1][key] for r in results) / k:>7.2f}")


if __name__ == "__main__":
    main()
