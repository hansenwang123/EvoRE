"""Paired comparison of runs on the test texts, from the predictions `evore eval` wrote.

    python3 scripts/compare_test.py --dataset gutbrainie \
        base=results/example/gutbrainie/evore/eval_test_v0 \
        final=results/example/gutbrainie/evore/eval_test_v2

The first entry is the reference: every other entry is compared with it (and with the second if present), by resampling texts.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evore.agents import Answer                           # noqa: E402
from evore.data import load_dataset                       # noqa: E402
from evore.evaluate import paired_difference, score       # noqa: E402


def load_answers(folder: Path) -> dict:
    raw = json.loads((folder / "predictions.json").read_text(encoding="utf-8"))
    return {item_id: Answer(relations=row.get("relations") or [], labels=row.get("labels") or {})
            for item_id, row in raw.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="gutbrainie")
    parser.add_argument("--json", help="also write the table here")
    parser.add_argument("runs", nargs="+", help="label=eval folder; the first is the reference")
    args = parser.parse_args()
    spec, splits = load_dataset(args.dataset)
    items = splits["test"]
    runs = [(label, Path(path)) for label, path in (entry.split("=", 1) for entry in args.runs)]
    answers = {label: load_answers(path) for label, path in runs}
    references = [runs[0][0]] + ([runs[1][0]] if len(runs) > 1 else [])
    rows = []
    for label, _ in runs:
        result = score(spec, items, answers[label])
        row = {"run": label, "score": result["score"], "precision": result["precision"], "recall": result["recall"],
               "predicted": result["predicted"], "tp": result["tp"]}
        for reference in references:
            if reference != label:
                row[f"vs_{reference}"] = paired_difference(spec, items, answers[label], answers[reference])
        rows.append(row)
    for row in rows:
        extra = "  ".join(f"{key[3:]}: {value['difference']:+.4f} [{value['ci95'][0]:+.4f}, {value['ci95'][1]:+.4f}] "
                          f"share>0 {value['share_above']:.2f}" for key, value in row.items() if key.startswith("vs_"))
        print(f"{row['run']:<14} F1 {row['score']:.4f}  P {row['precision']:.3f}  R {row['recall']:.3f}  "
              f"reported {row['predicted']:>5}  {extra}")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
