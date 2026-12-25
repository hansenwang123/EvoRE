"""Scores of every instruction version of one run name, on the validation set and on the test set.

Usage: python3 scripts/version_table.py <results folder of one model> [run name] [--write <summary.md>]
  e.g. python3 scripts/version_table.py results/example evore --write results/summary.md

Prints two markdown tables. With --write, the text between the markers
<!-- versions:start --> and <!-- versions:end --> in that file is replaced by them.
The validation scores come from instruction.json (recorded during training); the test scores from
eval_test_v<N>/metrics.json, where a missing folder is shown as not evaluated yet.
"""
import json
import sys
from pathlib import Path

DATASETS = [("gutbrainie", "GutBrainIE"), ("midred", "MiDRED"), ("microbiorel", "MicrobioRel (accuracy)"),
            ("recode", "RECoDe (accuracy)"), ("biored", "BioRED"), ("dimbre", "DiMB-RE")]
START, END = "<!-- versions:start -->", "<!-- versions:end -->"


def tables(root: Path, name: str) -> str:
    rows, width = [], 0
    for dataset, label in DATASETS:
        folder = root / dataset / name
        if not (folder / "instruction.json").is_file():
            continue
        versions = json.loads((folder / "instruction.json").read_text(encoding="utf-8"))["versions"]
        cases = json.loads((folder / "memory.json").read_text(encoding="utf-8"))["cases"]
        valid, test = [], []
        for i, v in enumerate(versions):
            later = [w["step"] for w in versions[i + 1:]]
            limit = min(later) - 1 if later else 10 ** 9
            memory = sum(1 for c in cases if c["step"] <= limit)
            valid.append(f"{v['valid']['score']:.3f}" + (f" (step {v['step']}, {memory} cases)" if v["version"] else ""))
            metrics = folder / f"eval_test_v{v['version']}" / "metrics.json"
            if metrics.is_file():
                m = json.loads(metrics.read_text(encoding="utf-8"))
                extra = f" (P {m['precision']:.3f} / R {m['recall']:.3f})" if m.get("metric") == "micro_f1" else ""
                test.append(f"{m['score']:.3f}{extra}")
            else:
                test.append("Not evaluated")
        rows.append((label, valid, test))
        width = max(width, len(versions))
    head = "| Dataset | " + " | ".join(f"v{i}" for i in range(width)) + " |\n|" + "---|" * (width + 1)
    out = []
    for title, pick in (("**Test scores** by version, with precision (P) and recall (R) for extraction tasks.", 2),
                        ("**Validation scores** by version, with the training step and number of retained cases.", 1)):
        out.append(title + "\n\n" + head)
        for row in rows:
            cells = row[pick] + [""] * (width - len(row[pick]))
            out.append(f"| {row[0]} | " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def main() -> int:
    args = [a for a in sys.argv[1:] if a != "--write"]
    write = "--write" in sys.argv
    target = Path(args.pop()) if write else None
    root, name = Path(args[0]), (args[1] if len(args) > 1 else "evore")
    text = tables(root, name)
    if not target:
        print(text)
        return 0
    doc = target.read_text(encoding="utf-8")
    if START not in doc or END not in doc:
        print(f"markers {START} … {END} not found in {target}", file=sys.stderr)
        return 1
    before, rest = doc.split(START, 1)
    after = rest.split(END, 1)[1]
    target.write_text(before + START + "\n" + text + END + after, encoding="utf-8")
    print("updated", target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
