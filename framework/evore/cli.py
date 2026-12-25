"""Command line.

    python3 -m evore datasets
    python3 -m evore train --dataset midred --name evore
    python3 -m evore eval  --dataset midred --name evore --split test
    python3 -m evore show  --dataset midred --name evore

Results go to results/<model>/<dataset>/<name>/, so that runs of different models never share a folder.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from . import llm as llm_module
from .agents import mock_handler
from .config import Config

from .data import LOADERS, SPLIT_NOTES, load_dataset
from .evaluate import score
from .instruction import InstructionStore, initial_instruction
from .memory import CaseMemory
from .train import Runner, Trainer, split_pool

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def model_tag(args) -> str:
    """The folder of the model in use: its name plus the reasoning effort, e.g. deepseek-v4.1-flash_low.
    Results of different models, or of one model at different reasoning efforts, are not comparable."""
    if args.llm == "mock":
        return "mock"
    llm_module.load_env_file(ROOT / ".env")
    if args.llm == "claude-cli":      # Claude through the local Claude Code command line
        tag = ((getattr(args, "model", None) or os.getenv("EVORE_CLAUDE_MODEL", "") or "claude-opus-5-5")
               + "_" + (os.getenv("EVORE_CLAUDE_EFFORT", "") or "medium"))
        return "".join(c if c.isalnum() or c in "._-" else "-" for c in tag)
    if args.llm == "claude-desktop":  # Claude of the desktop app, through the request queue
        tag = ((getattr(args, "model", None) or os.getenv("EVORE_DESKTOP_MODEL", "") or "claude-opus-5-5")
               + "_" + (os.getenv("EVORE_DESKTOP_EFFORT", "") or "high"))
        return "".join(c if c.isalnum() or c in "._-" else "-" for c in tag)
    model = getattr(args, "model", None) or os.getenv("GB_LLM_MODEL", "") or "unknown-model"
    effort = json.loads(os.getenv("GB_LLM_EXTRA_BODY", "") or "{}").get("reasoning_effort")
    tag = model + (f"_{effort}" if effort else "")
    return "".join(c if c.isalnum() or c in "._-" else "-" for c in tag)


def results_root(args) -> Path:
    """results, or the folder given with --results-root (e.g. results/test for trial runs)."""
    root = getattr(args, "results_root", None)
    return Path(root).resolve() if root else RESULTS


def run_dir(args) -> Path:
    return results_root(args) / model_tag(args) / args.dataset / args.name


def record(args, title: str, lines: list[str]):
    """Append an entry to the dataset's training record, results/<model>/<dataset>/training_log.md."""
    dataset = args.dataset
    path = results_root(args) / model_tag(args) / dataset / "training_log.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        path.write_text(
            f"# Training and evaluation log for {dataset}\n\n"
            f"{SPLIT_NOTES.get(dataset, '')}\n\n"
            "Each training or evaluation command adds an entry below.\n",
            encoding="utf-8",
        )
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(f"\n## {time.strftime('%Y-%m-%d %H:%M')} {title}\n" + "\n".join(f"- {line}" for line in lines) + "\n")


def command_line() -> str:
    return "python3 -m evore " + " ".join(sys.argv[1:])


def make_llm(args, folder: Path):
    trace = llm_module.Trace(folder / "trace.jsonl") if getattr(args, "trace", False) else None
    if args.llm == "mock":
        return llm_module.MockLLM(handler=mock_handler, trace=trace)
    llm_module.load_env_file(ROOT / ".env")
    cache = None if args.no_cache else ROOT / ".cache" / "llm"
    if args.llm == "claude-desktop":
        return llm_module.DesktopQueueLLM(model=args.model or None, queue_dir=ROOT / ".cache" / "desktop_queue",
                                          trace=trace, cache_dir=cache)
    if args.llm == "claude-cli":
        return llm_module.ClaudeCodeLLM(model=args.model or None, trace=trace, cache_dir=cache)
    return llm_module.ChatLLM(model=args.model or None, trace=trace,
                              cache_dir=None if args.no_cache else ROOT / ".cache" / "llm")


def make_config(args, folder: Path) -> Config:
    """Settings of an existing run are reused; options given on the command line override them."""
    cfg = Config.for_dataset(args.dataset)
    saved = folder / "config.json"
    if saved.is_file():
        settings = json.loads(saved.read_text(encoding="utf-8"))
        if settings.get("select_on", "valid") != "valid" or settings.get("error_view") != "proportional":
            raise ValueError("Incompatible training protocol. Choose another run name.")
        for key in vars(cfg):
            if key in settings:
                setattr(cfg, key, settings[key])
    for key in vars(cfg):
        value = getattr(args, key, None)
        if value is not None:
            setattr(cfg, key, value)
    if getattr(args, "no_memory", False):
        cfg.use_memory = False
    if getattr(args, "no_review", False):
        cfg.review = False
    return cfg


def cmd_datasets(args) -> int:
    for name in LOADERS:
        try:
            spec, splits = load_dataset(name)
        except FileNotFoundError as exc:
            print(f"{name:12s} missing {exc.filename}")
            continue
        parts = []
        for split, items in splits.items():
            size = (f"{sum(len(i.relations) for i in items)} relations" if spec.task == "extract"
                    else f"{sum(len(i.pairs) for i in items)} pairs")
            parts.append(f"{split}: {len(items)} {spec.unit}s, {size}")
        print(f"{name:12s} {spec.task:9s} {len(spec.entity_types):2d} entity types, {len(spec.relations):2d} relation types | "
              + " | ".join(parts))
    return 0


def cmd_train(args) -> int:
    folder = run_dir(args)
    cfg = make_config(args, folder)
    spec, splits = load_dataset(args.dataset)
    client = make_llm(args, folder)
    trainer = Trainer(cfg, spec, client, folder, splits["pool"])
    stopped = ""
    try:
        summary = trainer.run()
    except llm_module.StopRun as error:
        trainer._save()
        stopped = str(error)[:300]
    started = getattr(trainer, "started", None)
    usage = client.usage.snapshot()
    base = trainer.state["base"] or {}
    if started:
        progress = (
            f"Completed {trainer.state['step'] - started['step']} steps in this session "
            f"({trainer.state['step']} total). Instruction v{started['version']} to "
            f"v{trainer.store.current['version']}, memory cases {started['cases']} to {len(trainer.memory.cases)}, "
            f"validation {base.get('metric', '')} {started['valid']} to {base.get('score')}. "
            f"Rejected {len(trainer.store.rejected)} revisions in total."
        )
    else:
        progress = "Training stopped before the baseline validation finished."
    record(args, f"Training run `{args.name}`", [
        f"`{command_line()}`",
        f"Model `{client.name_for('extractor')}`",
        f"{len(trainer.update)} update texts and {len(trainer.valid)} validation texts "
        f"(validation fraction {cfg.valid_fraction}, seed {cfg.seed}).",
        f"Batch size {cfg.batch_size}, epochs {cfg.epochs}, retries after a hint {cfg.hint_rounds}, "
        f"Verifier comments {'enabled' if cfg.review else 'disabled'}, "
        f"up to {cfg.k_cases if cfg.use_memory else 0} cases per text, "
        f"minimum validation gain {cfg.min_delta}, instruction limit {cfg.max_instruction_chars} characters.",
        progress,
        f"Interrupted by {stopped}" if stopped else trainer.state["done"],
        f"{usage.get('calls', 0)} model calls and {usage.get('cache_hits', 0)} cache hits. "
        f"{usage.get('prompt_tokens', 0)} input tokens and {usage.get('completion_tokens', 0)} output tokens.",
        f"Run files in `{folder}/` include `log.jsonl`, `transcripts/` and `instructions/`.",
    ])
    if stopped:
        print(f"stopped: {stopped}\nThe run is saved; the same command continues it.", file=sys.stderr)
        return 2
    print(json.dumps({k: v for k, v in summary.items() if k != "validation"}, indent=2, ensure_ascii=False))
    print("validation:", summary["validation"]["summary"])
    print("results in", folder)
    return 0


def cmd_eval(args) -> int:
    folder = run_dir(args)
    cfg = make_config(args, folder)
    spec, splits = load_dataset(args.dataset)
    store = InstructionStore.load(folder / "instruction.json")
    if store.versions:
        version = store.current["version"] if args.version is None else args.version
        instruction = store.text(version)
        memory = CaseMemory.load(folder / "memory.json")
    else:                                   # no training under this name: the starting point
        version, instruction, memory = 0, initial_instruction(spec), CaseMemory()
    if args.version == 0:
        memory = CaseMemory()
    elif args.version is not None and store.versions and args.version != store.current["version"]:
        # the memory grew together with the instruction: keep only the cases that existed at that version
        last_step = next(v["step"] for v in store.versions if v["version"] == args.version)
        later = [v["step"] for v in store.versions if v["version"] > args.version]
        limit = (min(later) - 1) if later else last_step
        memory.cases = [case for case in memory.cases if case.step <= limit]
        memory._index = None
    items = splits["test"] if args.split == "test" else split_pool(cfg, spec, splits["pool"])[1]
    if args.limit:
        items = items[:args.limit]
    client = make_llm(args, folder)
    runner = Runner(cfg, spec, client)
    try:
        answers, failed = runner.predict(items, instruction, memory if cfg.use_memory else None)
    except llm_module.StopRun as error:
        print(f"stopped: {error}", file=sys.stderr)
        return 2
    result = score(spec, items, answers, ci=True)
    result.update({"dataset": args.dataset, "run": args.name, "split": args.split, "instruction_version": version,
                   "memory_cases": len(memory.cases) if cfg.use_memory else 0, "failed_calls": len(failed),
                   "fallback_calls": sum(1 for answer in answers.values() if answer.fallback),
                   "model": client.name, "usage": client.usage.snapshot()})
    tag = f"eval_{args.split}_v{version}" + ("" if cfg.use_memory else "_nomemory") + (f"_first{args.limit}" if args.limit else "")
    if version == 0 and memory.cases and cfg.use_memory:
        tag += "_with_memory"
    out = folder / tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "predictions.json").write_text(json.dumps(
        {item.item_id: {"relations": answers[item.item_id].relations, "labels": answers[item.item_id].labels}
         for item in items}, ensure_ascii=False, indent=1), encoding="utf-8")
    record(args, f"Evaluation of `{args.name}` ({args.split})", [
        f"`{command_line()}`",
        f"Model `{client.name_for('extractor')}`",
        f"{len(items)} texts, instruction v{version}, {result['memory_cases']} memory cases.",
        f"{result['summary']}. 95% confidence interval {result['ci95']}."
        + (f" Failed calls {len(failed)}." if failed else ""),
        f"Metrics and predictions in `{out}/`",
    ])
    print(f"{args.dataset} {args.split} ({len(items)} items), instruction v{version}, "
          f"{result['memory_cases']} memory cases: {result['summary']}; 95% interval {result['ci95']}"
          + (f"; {len(failed)} calls failed" if failed else ""))
    print("written to", out)
    return 0


def cmd_show(args) -> int:
    folder = run_dir(args)
    store = InstructionStore.load(folder / "instruction.json")
    if not store.versions:
        print("no run at", folder)
        return 1
    if args.text:
        print(store.text(args.version))
        return 0
    for version in store.versions:
        valid = version.get("valid") or {}
        print(f"v{version['version']} (step {version['step']}): validation {valid.get('score')}")
        for change in version.get("changes", []):
            print(f"    - {change.get('change', '')}")
    print(f"{len(store.rejected)} rewrites were tried and dropped; "
          f"{len(CaseMemory.load(folder / 'memory.json').cases)} memory cases")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evore", description="Self-evolving prompt and memory for relation extraction")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("datasets", help="list the datasets and their sizes").set_defaults(func=cmd_datasets)

    def common(p):
        p.add_argument("--dataset", required=True, choices=list(LOADERS))
        p.add_argument("--name", required=True, help="run name; results go to results/<model>/<dataset>/<name>/")
        p.add_argument("--llm", choices=["chat", "claude-cli", "claude-desktop", "mock"], default="chat",
                       help="chat: the gateway of .env; claude-cli: Claude through the local Claude Code command "
                            "line, without tools; claude-desktop: Claude of the desktop app, each prompt answered "
                            "by a subagent of the open session (see DesktopQueueLLM); mock: offline test, no model")
        p.add_argument("--model", default="", help="override GB_LLM_MODEL")
        p.add_argument("--no-cache", action="store_true", help="do not reuse stored replies")
        p.add_argument("--trace", action="store_true", help="write every prompt and reply to trace.jsonl")
        p.add_argument("--workers", type=int)
        p.add_argument("--k-cases", dest="k_cases", type=int, help="memory cases shown per text")
        p.add_argument("--no-memory", action="store_true", help="do not show memory cases")
        p.add_argument("--seed", type=int)
        p.add_argument("--valid-fraction", type=float, help="fraction of training documents held out (default 0.25)")
        p.add_argument("--results-root", dest="results_root", default="",
                       help="folder to write to instead of results (the model and dataset folders go below it)")

    train = sub.add_parser("train", help="evolve the instruction and the memory on a dataset")
    common(train)
    train.add_argument("--batch-size", dest="batch_size", type=int)
    train.add_argument("--epochs", type=int, help="complete passes over the update set")
    train.add_argument("--hint-rounds", dest="hint_rounds", type=int, choices=[0, 1])
    train.add_argument("--no-review", action="store_true", help="skip the Verifier's comments")
    train.add_argument("--min-delta", dest="min_delta", type=float)
    train.add_argument("--max-instruction-chars", dest="max_instruction_chars", type=int)
    train.add_argument("--keep-empty", action="store_true", default=None,
                       help="also train on extraction texts without annotated relations")
    train.add_argument("--max-changes", dest="max_changes_per_step", type=int,
                       help="statements the Reflector may change per step (default 3)")
    train.add_argument("--max-cases", dest="max_cases_per_step", type=int,
                       help="memory cases the Reflector may store per step (default 6)")
    train.set_defaults(func=cmd_train)

    evaluate = sub.add_parser("eval", help="score a run (or the starting instruction) on test or validation texts")
    common(evaluate)
    evaluate.add_argument("--split", choices=["test", "valid"], default="test")
    evaluate.add_argument("--version", type=int, help="instruction version (default: the latest)")
    evaluate.add_argument("--limit", type=int, help="only the first N items")
    evaluate.set_defaults(func=cmd_eval)

    show = sub.add_parser("show", help="list the instruction versions of a run")
    show.add_argument("--dataset", required=True, choices=list(LOADERS))
    show.add_argument("--name", required=True)
    show.add_argument("--text", action="store_true", help="print the instruction itself")
    show.add_argument("--version", type=int)
    show.add_argument("--results-root", dest="results_root", default="")
    show.set_defaults(func=cmd_show, llm="chat", model="")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
