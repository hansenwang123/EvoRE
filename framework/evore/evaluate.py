"""Scoring.

extract  : micro precision / recall / F1 over relations; the score is micro-F1.
classify : accuracy over pairs (the score) and macro-F1 over the labels that occur.
Confidence intervals come from resampling items.
"""
from __future__ import annotations

import random

from .agents import Answer, canonical
from .data import Item, Spec


def _prf(tp: float, predicted: float, gold: float) -> dict:
    precision = tp / predicted if predicted else 0.0
    recall = tp / gold if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4),
            "tp": int(tp), "predicted": int(predicted), "gold": int(gold)}


def _rows(spec: Spec, items: list[Item], answers: dict) -> list[tuple]:
    """Per item: (correct, predicted, gold) for extraction, (correct, pairs, pairs) for classification."""
    rows = []
    for item in items:
        answer = answers.get(item.item_id) or Answer()
        if spec.task == "extract":
            gold = {canonical(t, spec.symmetric) for t in item.relations}
            predicted = answer.triples(spec.symmetric)
            rows.append((len(gold & predicted), len(predicted), len(gold)))
        else:
            right = sum(1 for pid, _, _ in item.pairs if answer.labels.get(pid, {}).get("relation") == item.labels[pid])
            rows.append((right, len(item.pairs), len(item.pairs)))
    return rows


def _headline(spec: Spec, rows: list[tuple]) -> float:
    tp, predicted, gold = (sum(row[i] for row in rows) for i in range(3))
    if spec.task == "extract":
        return _prf(tp, predicted, gold)["f1"]
    return round(tp / gold, 4) if gold else 0.0


def score(spec: Spec, items: list[Item], answers: dict, ci: bool = False) -> dict:
    rows = _rows(spec, items, answers)
    tp, predicted, gold = (sum(row[i] for row in rows) for i in range(3))
    result = {"task": spec.task, "items": len(items), "score": _headline(spec, rows)}
    per: dict[str, list[int]] = {}       # label -> [tp, predicted, gold]
    for item in items:
        answer = answers.get(item.item_id) or Answer()
        if spec.task == "extract":
            gold_set = {canonical(t, spec.symmetric) for t in item.relations}
            predicted_set = answer.triples(spec.symmetric)
            for triple in predicted_set:
                per.setdefault(triple[1], [0, 0, 0])[1] += 1
                per[triple[1]][0] += triple in gold_set
            for triple in gold_set:
                per.setdefault(triple[1], [0, 0, 0])[2] += 1
        else:
            for pid, _, _ in item.pairs:
                said, truth = answer.labels.get(pid, {}).get("relation", ""), item.labels[pid]
                per.setdefault(truth, [0, 0, 0])[2] += 1
                if said:
                    per.setdefault(said, [0, 0, 0])[1] += 1
                    per[said][0] += said == truth
    result["per_relation"] = {label: _prf(*counts) for label, counts in sorted(per.items())}
    macro = [row["f1"] for row in result["per_relation"].values() if row["gold"]]
    result["macro_f1"] = round(sum(macro) / len(macro), 4) if macro else 0.0
    if spec.task == "extract":
        result.update({"metric": "micro_f1", **_prf(tp, predicted, gold)})
        result["summary"] = (f"micro-F1 {result['f1']:.3f} (precision {result['precision']:.3f}, "
                             f"recall {result['recall']:.3f}; {int(tp)} right of {int(predicted)} reported, "
                             f"{int(gold)} in the reference)")
    else:
        result.update({"metric": "accuracy", "accuracy": result["score"], "correct": int(tp), "pairs": int(gold)})
        result["summary"] = f"accuracy {result['score']:.3f} ({int(tp)} of {int(gold)} pairs), macro-F1 {result['macro_f1']:.3f}"
        negative = set(spec.raw.get("negative_labels") or [])
        if negative:      # also the usual relation-extraction figure: micro P / R / F1 over the other labels
            kept = [row for label, row in result["per_relation"].items() if label not in negative]
            positive = _prf(*(sum(row[key] for row in kept) for key in ("tp", "predicted", "gold")))
            result["positive_micro"] = positive
            result["summary"] += (f"; without {', '.join(sorted(negative))}: micro-F1 {positive['f1']:.3f} "
                                  f"(precision {positive['precision']:.3f}, recall {positive['recall']:.3f})")
    if ci and rows:
        rng = random.Random(13)
        samples = sorted(_headline(spec, [rows[rng.randrange(len(rows))] for _ in rows]) for _ in range(1000))
        result["ci95"] = [samples[24], samples[974]]
    return result


def paired_difference(spec: Spec, items: list[Item], answers_a: dict, answers_b: dict, samples: int = 2000) -> dict:
    """Score of a minus score of b on the same items, with an interval from resampling items."""
    rows_a, rows_b = _rows(spec, items, answers_a), _rows(spec, items, answers_b)
    rng = random.Random(13)
    differences = []
    for _ in range(samples):
        picks = [rng.randrange(len(items)) for _ in items]
        differences.append(_headline(spec, [rows_a[i] for i in picks]) - _headline(spec, [rows_b[i] for i in picks]))
    differences.sort()
    above = sum(1 for d in differences if d > 0) / samples
    return {"difference": round(_headline(spec, rows_a) - _headline(spec, rows_b), 4),
            "ci95": [round(differences[int(0.025 * samples)], 4), round(differences[int(0.975 * samples) - 1], 4)],
            "p_two_sided": round(2 * min(above, 1 - above), 4),
            "share_above": round(above, 4)}       # share of the resamples on which a scores higher than b
