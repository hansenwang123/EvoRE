"""The memory: solved cases from the training texts. A case is a short piece of text, what the annotators
recorded there, what the Extractor answered at first, and the lesson. For every new text the most similar
cases are retrieved and shown to the Extractor next to the instruction.

The instruction holds what can be said as a general statement; the memory holds the examples.
"""
from __future__ import annotations

import copy
import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .data import Item, split_sentences

_WORD = re.compile(r"[a-z][a-z0-9-]{2,}")
_STOP = set("the and for with that this was were are from has have had not but which their its into than then also "
            "been being between during after before both such these those can may more most other our study studies "
            "results using used use showed shown found".split())


def tokens(text: str) -> list[str]:
    return [word for word in _WORD.findall(text.lower()) if word not in _STOP]


@dataclass
class Case:
    cid: str
    item_id: str
    group: str                    # source document; a case is never shown for a text of its own document
    snippet: str                  # the sentences concerned, entities marked as "text"<type>
    reference: str                # what the annotators recorded
    mistake: str                  # what the Extractor answered at first
    lesson: str
    types: list = field(default_factory=list)   # the entity types involved
    step: int = 0


class CaseMemory:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.cases: list[Case] = []
        self._index = None

    @classmethod
    def load(cls, path: str | Path) -> "CaseMemory":
        store = cls(path)
        if Path(path).is_file():
            with open(path, encoding="utf-8") as handle:
                store.cases = [Case(**row) for row in json.load(handle).get("cases", [])]
        return store

    def save(self, path: str | Path | None = None):
        target = Path(path) if path else self.path
        if target is None:
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "w", encoding="utf-8") as handle:
            json.dump({"cases": [asdict(case) for case in self.cases]}, handle, ensure_ascii=False, indent=2)

    def clone(self) -> "CaseMemory":
        other = CaseMemory(self.path)
        other.cases = copy.deepcopy(self.cases)
        return other

    def add(self, case: Case) -> Case:
        case.cid = f"C{len(self.cases) + 1:04d}"
        self.cases.append(case)
        self._index = None
        return case

    # -- retrieval -------------------------------------------------------
    def _build(self):
        counts = [Counter(tokens(case.snippet)) for case in self.cases]
        document_frequency = Counter(word for count in counts for word in count)
        total = max(1, len(self.cases))
        idf = {word: math.log(1 + total / df) for word, df in document_frequency.items()}
        vectors = []
        for count in counts:
            vector = {word: tf * idf[word] for word, tf in count.items()}
            norm = math.sqrt(sum(value * value for value in vector.values())) or 1.0
            vectors.append({word: value / norm for word, value in vector.items()})
        self._index = (idf, vectors)

    def retrieve(self, item: Item, k: int) -> list[Case]:
        """The k cases most similar to any sentence of the item, from other documents. Similarity is the
        cosine of tf-idf word vectors; a case whose entity types all occur in the item gets a small bonus."""
        if k <= 0 or not self.cases:
            return []
        if self._index is None:
            self._build()
        idf, vectors = self._index
        queries = []
        for start, end in split_sentences(item.text) or [(0, len(item.text))]:
            count = Counter(word for word in tokens(item.text[start:end]) if word in idf)
            vector = {word: tf * idf[word] for word, tf in count.items()}
            norm = math.sqrt(sum(value * value for value in vector.values()))
            if norm:
                queries.append({word: value / norm for word, value in vector.items()})
        present = {entity.label for entity in item.entities}
        scored = []
        for case, vector in zip(self.cases, vectors):
            if case.group == item.group:
                continue
            best = max((sum(value * vector.get(word, 0.0) for word, value in query.items()) for query in queries),
                       default=0.0)
            if case.types and set(case.types) <= present:
                best += 0.05
            if best > 0:
                scored.append((-best, case.cid, case))
        return [case for _, _, case in sorted(scored, key=lambda row: row[:2])[:k]]


def render_cases(cases: list[Case]) -> str:
    blocks = []
    for case in cases:
        lines = [f"[{case.cid}] {case.snippet}", f"  Annotators recorded: {case.reference}"]
        if case.mistake:
            lines.append(f"  A first attempt answered: {case.mistake}")
        if case.lesson:
            lines.append(f"  Lesson: {case.lesson}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)
