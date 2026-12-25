"""The instruction: the Extractor's prompt. One text, read in full in every call, rewritten by the
Reflector during training. Every accepted rewrite is a new version; rejected ones are kept on record.

Version 0 is generated from the dataset's spec and holds only what the dataset itself provides.
"""
from __future__ import annotations

import json
from pathlib import Path

from .data import Spec

UNIT_WORDS = {"abstract": "the title and abstract of a scientific article", "paragraph": "a paragraph of a scientific article",
              "sentence": "one sentence of a scientific article", "text": "a text"}


def initial_instruction(spec: Spec) -> str:
    """Version 0 contains the task, the labels and the permitted combinations from the spec."""
    entity_defs = {e["label"]: e.get("definition", "") for e in spec.entity_types}
    relation_defs = {r["label"]: r.get("definition", "") for r in spec.relations}
    unit = UNIT_WORDS.get(spec.unit, "a text")
    if spec.task == "extract":
        task = (f"You are given {unit} in which the entities are already marked. List every relation between two of "
                "these entities that the annotators of this dataset would have recorded. A relation has a head entity, "
                "a relation type and a tail entity; the direction matters.")
    else:
        task = (f"You are given {unit} in which the entities are already marked, and a list of entity pairs. For every "
                "pair, choose the one relation type the annotators of this dataset assigned to it. Some of the types "
                "say that the two entities are not related.")
    parts = ["# Task\n" + (spec.about + " " if spec.about else "") + task]
    parts.append("# Entity types\n" + "\n".join(
        f"- {e['label']}" + (f": {entity_defs[e['label']]}" if entity_defs.get(e["label"]) else "")
        for e in spec.entity_types))
    parts.append("# Relation types\n" + "\n".join(
        f"- {r['label']}" + (f": {relation_defs[r['label']]}" if relation_defs.get(r["label"]) else "")
        + (" (holds in both directions; report it once)" if r.get("symmetric") else "") for r in spec.relations))
    if spec.task == "extract" and spec.combinations:
        everything = all("*" in c["head"] and "*" in c["tail"] for c in spec.combinations)
        if everything:
            parts.append("# Permitted combinations\nAny relation type may hold between entities of any two types.")
        else:
            parts.append("# Permitted combinations (head type -> tail type: relation types)\n" + "\n".join(
                f"- {' / '.join(c['head'])} -> {' / '.join(c['tail'])}: {' / '.join(c['relations'])}"
                for c in spec.combinations) + "\nNo other combination is ever recorded.")
    parts.append("# How to decide: general method\n(Nothing has been learned yet.)")
    parts.append("# How to decide: conventions of this dataset\n(Nothing has been learned yet.)")
    return "\n\n".join(parts)


def check_instruction(text: str, spec: Spec, max_chars: int) -> str:
    """Why a rewritten instruction cannot be used, or "" when it can."""
    if not text.strip():
        return "the instruction is empty"
    if len(text) > max_chars:
        return f"the instruction has {len(text)} characters; the limit is {max_chars}"
    missing = [label for label in spec.relation_labels if label not in text]
    if missing:
        return "the instruction no longer names these relation types: " + ", ".join(missing)
    return ""


class InstructionStore:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.versions: list[dict] = []     # accepted versions, in order; the last one is current
        self.rejected: list[dict] = []     # rewrites that failed validation

    @classmethod
    def load(cls, path: str | Path) -> "InstructionStore":
        store = cls(path)
        if Path(path).is_file():
            with open(path, encoding="utf-8") as handle:
                raw = json.load(handle)
            store.versions, store.rejected = raw.get("versions", []), raw.get("rejected", [])
        return store

    def save(self):
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as handle:
            json.dump({"versions": self.versions, "rejected": self.rejected}, handle, ensure_ascii=False, indent=2)
        for version in self.versions:           # also as plain text, to read and diff
            target = self.path.parent / "instructions" / f"v{version['version']}.txt"
            if not target.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(version["text"], encoding="utf-8")

    @property
    def current(self) -> dict:
        return self.versions[-1]

    def text(self, version: int | None = None) -> str:
        if version is None:
            return self.current["text"]
        return next(v["text"] for v in self.versions if v["version"] == version)

    def start(self, text: str, note: str = "generated from the dataset spec"):
        self.versions.append({"version": 0, "text": text, "step": 0, "analysis": note, "changes": [], "valid": None})

    def accept(self, text: str, step: int, analysis: str, changes: list, valid: dict) -> dict:
        version = {"version": self.current["version"] + 1, "text": text, "step": step, "analysis": analysis,
                   "changes": changes, "valid": valid}
        self.versions.append(version)
        return version

    def reject(self, text: str, step: int, analysis: str, changes: list, valid: dict | None, why: str,
               base: dict | None = None):
        row = {"step": step, "based_on": self.current["version"], "text": text, "analysis": analysis,
               "changes": changes, "valid": valid, "why": why}
        if base is not None:
            row["base"] = base
        self.rejected.append(row)
