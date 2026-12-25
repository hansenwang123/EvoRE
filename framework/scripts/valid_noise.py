"""How noisy is the validation score? Answer the same validation texts several times with the same instruction
and memory, and see how far the score moves when nothing but the model's sampling changes.

    python3 scripts/valid_noise.py --dataset gutbrainie --run evore --versions 0 2 --reps 3

For every version, answer 0 is read from the framework's cache (the answers training saw); answers 1..reps
are fresh: each has its own empty cache under the output folder, so a stopped run continues where it was and
no answer is paid for twice. The validation texts are the ones the run used (its config: valid_fraction,
seed). The memory of a version is the cases that existed when that version was accepted.

Results go to results/test/<model>/<dataset>_valid_noise_<run>/: per answer set a folder with
predictions.json and metrics.json, and summary.json / report.md with the comparisons.
"""
from __future__ import annotations

import argparse
import itertools
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evore import llm as llm_module                      # noqa: E402
from evore.agents import Answer                          # noqa: E402
from evore.cli import RESULTS, model_tag                 # noqa: E402
from evore.config import Config                          # noqa: E402
from evore.data import load_dataset                      # noqa: E402
from evore.evaluate import paired_difference, score      # noqa: E402
from evore.instruction import InstructionStore           # noqa: E402
from evore.memory import CaseMemory                      # noqa: E402
from evore.train import Runner, split_pool               # noqa: E402


def version_memory(store: InstructionStore, memory: CaseMemory, version: int) -> CaseMemory:
    """The cases that existed when `version` was accepted (as `evore eval --version` does)."""
    kept = CaseMemory()
    if version == 0:
        return kept
    later = [v["step"] for v in store.versions if v["version"] > version]
    if later:
        limit = min(later) - 1
        kept.cases = [case for case in memory.cases if case.step <= limit]
    else:
        kept.cases = list(memory.cases)
    return kept


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="gutbrainie")
    parser.add_argument("--run", default="evore")
    parser.add_argument("--versions", type=int, nargs="+", default=[0, 2])
    parser.add_argument("--reps", type=int, default=3, help="fresh answer sets per version (besides the cached one)")
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()

    tag = model_tag(argparse.Namespace(llm="chat", model=None))
    run = RESULTS / tag / args.dataset / args.run
    out = RESULTS / "test" / tag / f"{args.dataset}_valid_noise_{args.run}"
    out.mkdir(parents=True, exist_ok=True)

    cfg = Config(dataset=args.dataset)
    for key, value in json.loads((run / "config.json").read_text(encoding="utf-8")).items():
        if hasattr(cfg, key):
            setattr(cfg, key, value)
    spec, splits = load_dataset(args.dataset)
    _, valid = split_pool(cfg, spec, splits["pool"])
    store = InstructionStore.load(run / "instruction.json")
    memory = CaseMemory.load(run / "memory.json")
    recorded = {v["version"]: (v.get("valid") or {}).get("score") for v in store.versions}

    llm_module.load_env_file(ROOT / ".env")
    clients = {0: llm_module.ChatLLM(cache_dir=ROOT / ".cache" / "llm")}
    for rep in range(1, args.reps + 1):
        clients[rep] = llm_module.ChatLLM(cache_dir=out / "cache" / f"rep{rep}")
    runners = {rep: Runner(cfg, spec, client) for rep, client in clients.items()}
    setups = {v: (store.text(v), version_memory(store, memory, v)) for v in args.versions}

    answers: dict[tuple, dict] = {(v, r): {} for v in args.versions for r in clients}
    failed: dict[tuple, list] = {(v, r): [] for v in args.versions for r in clients}
    tasks = [(v, r, item) for r in clients for v in args.versions for item in valid]
    done = [0]
    started = time.time()

    def work(task):
        version, rep, item = task
        instruction, mem = setups[version]
        runner = runners[rep]
        try:
            answer = runner.extractor.answer(item, instruction, runner.cases_for(item, mem))
        except llm_module.StopRun:
            raise
        except llm_module.LLMError:
            failed[(version, rep)].append(item.item_id)
            answer = Answer()
        answers[(version, rep)][item.item_id] = answer
        done[0] += 1
        if done[0] % 20 == 0:
            print(f"{done[0]}/{len(tasks)} answers, {time.time() - started:.0f}s", flush=True)

    print(f"{args.dataset} {args.run}: {len(valid)} validation texts, versions {args.versions}, "
          f"1 cached + {args.reps} fresh answer sets each; {len(tasks)} answers; output {out}", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(work, tasks))

    # -- per answer set -------------------------------------------------------------
    rows = []
    for (version, rep), got in sorted(answers.items()):
        result = score(spec, valid, got)
        folder = out / f"v{version}_rep{rep}"
        folder.mkdir(exist_ok=True)
        result.update({"version": version, "rep": rep, "cached": rep == 0, "failed_calls": len(failed[(version, rep)]),
                       "fallback_calls": sum(1 for a in got.values() if a.fallback),
                       "memory_cases": len(setups[version][1].cases), "model": clients[rep].name})
        (folder / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        (folder / "predictions.json").write_text(json.dumps(
            {item.item_id: got[item.item_id].relations for item in valid}, ensure_ascii=False, indent=1), encoding="utf-8")
        rows.append({k: result[k] for k in ("version", "rep", "cached", "score", "precision", "recall", "tp",
                                             "predicted", "gold", "failed_calls", "fallback_calls")})

    # -- comparisons ---------------------------------------------------------------------
    def triples(version, rep, item_id):
        return answers[(version, rep)][item_id].triples(spec.symmetric)

    per_version, same_pairs, doc_stability = {}, [], {}
    for version in args.versions:
        scores = [row["score"] for row in rows if row["version"] == version]
        per_version[version] = {"scores": scores, "mean": round(statistics.mean(scores), 4),
                                "sd": round(statistics.stdev(scores), 4) if len(scores) > 1 else 0.0,
                                "min": min(scores), "max": max(scores),
                                "range": round(max(scores) - min(scores), 4),
                                "recorded_in_training": recorded.get(version)}
        for a, b in itertools.combinations(sorted(clients), 2):
            diff = paired_difference(spec, valid, answers[(version, a)], answers[(version, b)])
            same_pairs.append({"version": version, "a": a, "b": b, **diff})
        identical, jaccards = 0, []
        for item in valid:
            sets = [triples(version, rep, item.item_id) for rep in sorted(clients)]
            identical += all(s == sets[0] for s in sets)
            for x, y in itertools.combinations(sets, 2):
                union = x | y
                jaccards.append(len(x & y) / len(union) if union else 1.0)
        doc_stability[version] = {"texts_with_identical_answers": identical, "texts": len(valid),
                                  "mean_jaccard_between_answer_sets": round(statistics.mean(jaccards), 4) if jaccards else None}

    cross = []
    if len(args.versions) >= 2:
        low, high = min(args.versions), max(args.versions)
        for rep in sorted(clients):
            cross.append({"rep": rep, **paired_difference(spec, valid, answers[(high, rep)], answers[(low, rep)])})
        cross_all = [{"rep_high": a, "rep_low": b,
                      "difference": round(next(r["score"] for r in rows if r["version"] == high and r["rep"] == a)
                                          - next(r["score"] for r in rows if r["version"] == low and r["rep"] == b), 4)}
                     for a in sorted(clients) for b in sorted(clients)]
    else:
        cross_all = []

    rejected = [r["valid"]["score"] for r in store.rejected if r.get("valid")]
    threshold = cfg.min_delta
    summary = {"dataset": args.dataset, "run": args.run, "model": clients[0].name, "model_folder": tag,
               "validation_texts": len(valid), "versions": args.versions,
               "fresh_reps": args.reps, "threshold_min_delta": threshold, "answer_sets": rows,
               "per_version": per_version, "same_version_pairs": same_pairs, "doc_stability": doc_stability,
               "high_minus_low_same_rep": cross, "high_minus_low_all_combinations": cross_all,
               "rejected_rewrite_scores": rejected,
               "usage": {rep: client.usage.snapshot() for rep, client in clients.items()}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"per_version": per_version, "doc_stability": doc_stability,
                      "high_minus_low_same_rep": cross}, indent=2, ensure_ascii=False))
    cost = sum(client.usage.snapshot().get("cost_usd", 0) for client in clients.values())
    print(f"done in {time.time() - started:.0f}s; list cost of fresh calls ${cost:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
