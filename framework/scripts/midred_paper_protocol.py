"""Score extraction-form MiDRED predictions the way the MiDRED paper evaluates: only the entity pairs the
annotators labelled (491 distinct pairs in the test file), four labels including "no relation". A pair the
model reported takes the reported type; a pair it did not report counts as "no relation". No model calls.

    python3 scripts/midred_paper_protocol.py <run folder> [eval_test_v0 eval_test_v7 ...]
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evore.data import DATA_ROOT, load_dataset   # noqa: E402

run = Path(sys.argv[1])
tags = sys.argv[2:] or sorted((p.name for p in run.glob("eval_test_v*") if p.is_dir() and "_" not in p.name[len("eval_test_v"):]),
                              key=lambda name: int(name[len("eval_test_v"):]))
test = load_dataset("midred")[1]["test"]
rows = [json.loads(line) for line in open(DATA_ROOT / "MiDRED/decrypted_test.json", encoding="utf-8") if line.strip()]
pool = set()
for item in load_dataset("midred_pairs")[1]["pool"]:
    for _, head, tail in item.pairs:
        pool.add((item.text, item.entity(head).spans[0], item.entity(tail).spans[0]))
pairs, seen = [], set()
for item, row in zip(test, rows):
    starts, ends, cursor = [], [], 0
    for index, token in enumerate(row["text"]):
        cursor += 1 if index else 0
        starts.append(cursor)
        cursor += len(token)
        ends.append(cursor)
    by_span = {entity.spans[0]: entity.eid for entity in item.entities}
    for h0, h1, t0, t1, label in row["relations"]:
        head, tail = (starts[h0], ends[h1]), (starts[t0], ends[t1])
        key = (str(row["pmid"]), item.text, head, tail)
        if key in seen:
            continue
        seen.add(key)
        pairs.append({"item": item.item_id, "h": by_span[head], "t": by_span[tail], "gold": str(label),
                      "in_pool": (item.text, head, tail) in pool})


def stats(predicted, indexes):
    right = sum(predicted[i] == pairs[i]["gold"] for i in indexes)
    tp = sum(predicted[i] == pairs[i]["gold"] != "no relation" for i in indexes)
    said = sum(predicted[i] != "no relation" for i in indexes)
    gold = sum(pairs[i]["gold"] != "no relation" for i in indexes)
    p, r = (tp / said if said else 0.0), (tp / gold if gold else 0.0)
    return {"pairs": len(indexes), "accuracy": round(right / len(indexes), 4),
            "micro_f1_without_no_relation": round(2 * p * r / (p + r) if p + r else 0.0, 4),
            "precision": round(p, 4), "recall": round(r, 4)}


everything = list(range(len(pairs)))
clean = [i for i in everything if not pairs[i]["in_pool"]]
groups: dict = {}
for i in everything:
    groups.setdefault(pairs[i]["item"], []).append(i)
groups = list(groups.values())
out = {}
for tag in tags:
    raw = json.loads((run / tag / "predictions.json").read_text(encoding="utf-8"))
    predicted = []
    for pair in pairs:
        said = [r["relation"] for r in raw[pair["item"]]["relations"] if r["head"] == pair["h"] and r["tail"] == pair["t"]]
        predicted.append(said[0] if said else "no relation")
    rng, f1s = random.Random(13), []
    for _ in range(2000):
        sample = [i for group in (groups[rng.randrange(len(groups))] for _ in groups) for i in group]
        f1s.append(stats(predicted, sample)["micro_f1_without_no_relation"])
    f1s.sort()
    out[tag] = {"all": stats(predicted, everything), "not_in_training_pool": stats(predicted, clean),
                "micro_f1_ci95": [f1s[50], f1s[1949]]}
    row = out[tag]["all"]
    print(f"{tag}: accuracy {row['accuracy']:.3f}, micro-F1 without no relation {row['micro_f1_without_no_relation']:.3f} "
          f"(precision {row['precision']:.3f}, recall {row['recall']:.3f}), 95% interval {out[tag]['micro_f1_ci95']}; "
          f"not in the training pool ({len(clean)} pairs): {out[tag]['not_in_training_pool']['micro_f1_without_no_relation']:.3f}")
(run / "paper_protocol.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
