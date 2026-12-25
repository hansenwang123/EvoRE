"""Prediction and the training loop.

One training step, on a batch of update texts:
  1. The Extractor answers with the current instruction and memory. Only this first answer counts as the score.
  2. The Verifier grades it against the reference (code), gives a hint without the answers, and the
     Extractor answers again.
  3. The Verifier comments on every error.
  4. The Reflector reads the exchange, rewrites the instruction and picks cases for the memory.
  5. The rewritten instruction and the enlarged memory are tried on the held-out validation texts and kept
     only if the score rises by more than min_delta; otherwise both are dropped and the rewrite is put on record.
Each epoch visits every update text once, including the final partial batch.
Everything is saved after every step, so a stopped run continues where it was.
"""
from __future__ import annotations

import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .agents import Answer, Extractor, Reflector, Transcript, Verifier
from .config import Config
from .data import Item, Spec, split_by_group
from .evaluate import score
from .instruction import InstructionStore, check_instruction, initial_instruction
from .llm import BaseLLM, LLMError, StopRun
from .memory import CaseMemory


class Runner:
    """The agents and how a set of texts is answered."""

    def __init__(self, cfg: Config, spec: Spec, llm: BaseLLM):
        self.cfg, self.spec, self.llm = cfg, spec, llm
        self.extractor = Extractor(llm, spec, cfg)
        self.verifier = Verifier(llm, spec, cfg)
        self.reflector = Reflector(llm, spec, cfg, self.verifier)

    def _map(self, work, things: list) -> list:
        if self.cfg.workers <= 1 or len(things) <= 1:
            return [work(thing) for thing in things]
        with ThreadPoolExecutor(max_workers=self.cfg.workers) as pool:
            return list(pool.map(work, things))

    def cases_for(self, item: Item, memory: CaseMemory | None):
        if memory is None or not self.cfg.use_memory:
            return []
        return memory.retrieve(item, self.cfg.k_cases)

    def predict(self, items: list[Item], instruction: str, memory: CaseMemory | None) -> tuple[dict, list[str]]:
        """({item id: Answer}, ids of the items whose call failed). A failed item gets an empty answer."""
        failed: list[str] = []

        def work(item: Item):
            try:
                return self.extractor.answer(item, instruction, self.cases_for(item, memory))
            except StopRun:
                raise
            except LLMError:
                failed.append(item.item_id)
                return Answer()

        answers = self._map(work, items)
        return {item.item_id: answer for item, answer in zip(items, answers)}, failed


def split_pool(cfg: Config, spec: Spec, pool: list[Item]) -> tuple[list[Item], list[Item]]:
    """Partition training documents into update and validation groups."""
    if not 0 < cfg.valid_fraction < 1:
        raise ValueError("valid_fraction must be between 0 and 1")
    update, valid = split_by_group(pool, cfg.valid_fraction, cfg.seed)
    # An unannotated extraction text may have missing labels. Keep it only on explicit request.
    if spec.task == "extract" and not cfg.keep_empty:
        update = [item for item in update if item.relations]
    if not update or not valid:
        raise ValueError("Need both update and validation examples. Check the dataset and valid_fraction.")
    return update, valid


class Trainer(Runner):
    def __init__(self, cfg: Config, spec: Spec, llm: BaseLLM, run_dir: Path, pool: list[Item], log=print):
        super().__init__(cfg, spec, llm)
        if cfg.epochs < 1 or cfg.batch_size < 1:
            raise ValueError("epochs and batch_size must be positive")
        self.run_dir, self.log = Path(run_dir), log
        self.update, self.valid = split_pool(cfg, spec, pool)
        split = {"select_on": "valid", "update": [item.item_id for item in self.update],
                 "valid": [item.item_id for item in self.valid]}
        split_path = self.run_dir / "split.json"
        if split_path.is_file():
            previous = json.loads(split_path.read_text(encoding="utf-8"))
            if any(previous.get(key) != split[key] for key in ("update", "valid")):
                raise ValueError("The saved data split differs. Use a new run name or restore the original split.")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.by_id = {item.item_id: item for item in self.update}
        self.store = InstructionStore.load(self.run_dir / "instruction.json")
        if not self.store.versions:
            self.store.start(initial_instruction(spec), note="generated from the dataset spec")
            self.store.save()
        self.memory = CaseMemory.load(self.run_dir / "memory.json")
        self.state = {"step": 0, "epoch": 0, "order": [], "cursor": 0, "base": None, "done": ""}
        if (self.run_dir / "state.json").is_file():
            self.state.update(json.loads((self.run_dir / "state.json").read_text(encoding="utf-8")))
        (self.run_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
        split_path.write_text(json.dumps(split), encoding="utf-8")

    # -- bookkeeping -------------------------------------------------------
    def _save(self):
        self.store.save()
        self.memory.save(self.run_dir / "memory.json")
        (self.run_dir / "state.json").write_text(json.dumps(self.state, indent=2), encoding="utf-8")
        (self.run_dir / "usage.json").write_text(json.dumps(self.llm.usage.snapshot(), indent=2), encoding="utf-8")

    def _log_row(self, row: dict):
        with open(self.run_dir / "log.jsonl", "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _valid(self, instruction: str, memory: CaseMemory) -> dict:
        """Score the joint instruction and case memory on the full validation split."""
        answers, failed = self.predict(self.valid, instruction, memory)
        result = score(self.spec, self.valid, answers)
        result["failed_calls"] = len(failed)
        result["fallback_calls"] = sum(1 for answer in answers.values() if answer.fallback)
        if result["failed_calls"] or result["fallback_calls"]:
            result["summary"] += (f"; {result['failed_calls']} calls failed, "
                                  f"{result['fallback_calls']} answered by the fast setting")
        # Keep the validation history compact.
        result["per_relation"] = {label: {k: row[k] for k in ("tp", "predicted", "gold")}
                                  for label, row in result.get("per_relation", {}).items()}
        return result

    # -- one training text -------------------------------------------------
    def _exchange(self, item: Item) -> Transcript | None:
        instruction = self.store.text()
        try:
            cases = self.cases_for(item, self.memory)
            first = self.extractor.answer(item, instruction, cases)
            transcript = Transcript(item, first, self.verifier.grade(item, first))
            if transcript.errors and self.cfg.hint_rounds > 0:
                transcript.hint = self.verifier.hint(item, first, transcript.errors)
                transcript.second = self.extractor.answer(item, instruction, cases, previous=first,
                                                          feedback=transcript.hint)
                transcript.new_errors = self.verifier.settle(item, transcript.errors, transcript.second)
            return transcript
        except StopRun:
            raise
        except LLMError:
            return None

    def _review(self, transcript: Transcript):
        try:
            self.verifier.review(transcript)
        except StopRun:
            raise
        except LLMError:
            pass                    # the errors go to the Reflector without comments

    # -- one step ----------------------------------------------------------
    def step(self, batch: list[Item]) -> dict:
        cfg, step = self.cfg, self.state["step"] + 1
        version = self.store.current["version"]
        transcripts = [t for t in self._map(self._exchange, batch) if t is not None]
        number = 0
        for transcript in transcripts:
            for error in transcript.errors:
                number += 1
                error.xid, error.item_id = f"X{number}", transcript.item.item_id
        if cfg.review:
            self._map(self._review, [t for t in transcripts if t.errors])
        graded = [t.item for t in transcripts]
        first = score(self.spec, graded, {t.item.item_id: t.first for t in transcripts})
        second = score(self.spec, graded, {t.item.item_id: t.second or t.first for t in transcripts})
        target = self.run_dir / "transcripts" / f"step_{step:04d}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps([t.to_dict() for t in transcripts], ensure_ascii=False, indent=1), encoding="utf-8")
        row = {"step": step, "epoch": self.state["epoch"] + 1, "items": [item.item_id for item in batch],
               "failed_items": len(batch) - len(transcripts), "instruction_version": version,
               "memory_cases": len(self.memory.cases), "batch_score": first["score"],
               "batch_score_after_hint": second["score"], "errors": number,
               "fixed_after_hint": sum(1 for t in transcripts for e in t.errors if e.status == "fixed"),
               "kept": False, "decision": ""}
        if number == 0:
            row["decision"] = "no errors in this batch; nothing to learn from"
            return row

        proposal = self.reflector.propose(
            self.store.text(), transcripts, first, self.store.rejected, base=self.state["base"],
            valid_of={row["version"]: row.get("valid") for row in self.store.versions})
        problem = check_instruction(proposal["instruction"], self.spec, cfg.max_instruction_chars)
        changed = not problem and proposal["instruction"] != self.store.text()
        candidate_text = proposal["instruction"] if changed else self.store.text()
        candidate_memory = self.memory.clone()
        for transcript, error, lesson in proposal["cases"]:
            candidate_memory.add(self.reflector.make_case(transcript, error, lesson, step))
        added = len(candidate_memory.cases) - len(self.memory.cases)
        row.update({"analysis": proposal["analysis"], "changes": proposal["changes"],
                    "instruction_changed": changed, "instruction_problem": problem, "cases_proposed": added,
                    "instruction_repairs": proposal.get("repairs", 0), "instruction_chars": len(candidate_text),
                    "changes_listed": len(proposal["changes"])})
        if not changed and not added:
            row["decision"] = "the Reflector proposed nothing usable" + (f" ({problem})" if problem else "")
            return row

        # The instruction and memory form one candidate. A rejection leaves both unchanged.
        base = self.state["base"]
        trial = self._valid(candidate_text, candidate_memory)
        delta = trial["score"] - base["score"]
        keep = trial["score"] > base["score"] + cfg.min_delta
        row.update({"valid_before": base["score"], "valid_after": trial["score"],
                    "valid_failed_calls": trial["failed_calls"], "valid_fallback_calls": trial["fallback_calls"],
                    "tried": {"both": {"score": trial["score"], "delta": round(delta, 4), "pass": keep}},
                    "chosen": "both" if keep else ""})
        comparison = f"validation {base['score']:.4f} -> {trial['score']:.4f}"
        if keep:
            if changed:
                self.store.accept(candidate_text, step, proposal["analysis"], proposal["changes"], trial)
            self.memory = candidate_memory
            self.state["base"] = trial
            row.update({"kept": True, "instruction_version": self.store.current["version"],
                        "memory_cases": len(self.memory.cases), "decision": f"kept: {comparison}"})
        else:
            row["decision"] = f"dropped: {comparison}, gain must exceed {cfg.min_delta}"
            if changed:
                self.store.reject(candidate_text, step, proposal["analysis"], proposal["changes"], trial,
                                  row["decision"], base=base)
        if trial["failed_calls"] or trial["fallback_calls"]:
            row["decision"] += (f" ({trial['failed_calls']} validation calls failed, "
                                f"{trial['fallback_calls']} answered by the fast setting)")
        return row

    # -- the loop ------------------------------------------------------------
    def run(self) -> dict:
        cfg, state = self.cfg, self.state
        self.log(f"{self.spec.name}: {len(self.update)} update texts, {len(self.valid)} validation texts; "
                 f"instruction v{self.store.current['version']}, {len(self.memory.cases)} memory cases")
        if state["base"] is None:
            state["base"] = self._valid(self.store.text(), self.memory)
            if self.store.current["valid"] is None:
                self.store.current["valid"] = state["base"]
            self._save()
        self.log(f"validation before this run: {state['base']['summary']}")
        self.started = {"step": state["step"], "version": self.store.current["version"],
                        "cases": len(self.memory.cases), "valid": state["base"]["score"]}
        state["done"] = ""
        while state["epoch"] < cfg.epochs:
            if not state["order"]:
                order = [item.item_id for item in self.update]
                random.Random(cfg.seed + state["epoch"]).shuffle(order)
                state["order"], state["cursor"] = order, 0
            ids = state["order"][state["cursor"]:state["cursor"] + cfg.batch_size]
            batch = [self.by_id[item_id] for item_id in ids]
            started = time.time()
            row = self.step(batch)
            row["seconds"] = round(time.time() - started, 1)
            state["step"] += 1
            state["cursor"] += len(batch)
            self._log_row(row)
            self.log(f"step {row['step']}: batch {row['batch_score']:.3f} (after hint {row['batch_score_after_hint']:.3f}), "
                     f"{row['errors']} errors, {row['fixed_after_hint']} fixed after hint | {row['decision']} | "
                     f"instruction v{row['instruction_version']}, {row['memory_cases']} cases, {row['seconds']}s")
            if state["cursor"] >= len(state["order"]):
                state["epoch"] += 1
                state["order"], state["cursor"] = [], 0
            self._save()
        state["done"] = f"completed {cfg.epochs} full epoch(s) over the update set"
        self._save()
        summary = {"dataset": self.spec.name, "steps": state["step"], "stopped": state["done"],
                   "instruction_version": self.store.current["version"], "memory_cases": len(self.memory.cases),
                   "validation": state["base"],
                   "versions": [{"version": v["version"], "step": v["step"],
                                 "valid": (v["valid"] or {}).get("score")} for v in self.store.versions],
                   "rejected_rewrites": len(self.store.rejected)}
        (self.run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return summary
