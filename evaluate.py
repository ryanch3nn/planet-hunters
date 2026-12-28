"""Score binary candidate predictions without third-party dependencies."""
import argparse
import csv
import json
from math import isfinite


def ratio(a, b):
    return a / b if b else None


def evaluate(rows, threshold=0.5):
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between zero and one")
    counts = [[0, 0], [0, 0]]
    seen = set()
    for line, row in enumerate(rows, 2):
        key = (row.get("star_id") or "").strip()
        label = (row.get("label") or "").strip()
        if not key or key in seen or label not in {"0", "1"}:
            raise ValueError(f"Missing or duplicate ID or invalid label on line {line}")
        seen.add(key)
        score = float(row.get("score") or "nan")
        if not isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"Invalid score on line {line}")
        counts[int(label)][int(score >= threshold)] += 1
    if not seen:
        raise ValueError("No observations")
    (tn, fp), (fn, tp) = counts
    return dict(n=len(seen), threshold=threshold, tn=tn, fp=fp, fn=fn, tp=tp,
                prevalence=(tp+fn)/len(seen), accuracy=(tp+tn)/len(seen),
                precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn),
                f1=ratio(2*tp, 2*tp+fp+fn))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    try:
        with open(args.csv_path, newline="", encoding="utf-8-sig") as f:
            print(json.dumps(evaluate(csv.DictReader(f), args.threshold), indent=2))
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
