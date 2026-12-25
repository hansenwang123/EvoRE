"""The three agents.

Extractor : reads the instruction, the retrieved memory cases and a text with its entities, and answers.
            The only agent that works at prediction time.
Verifier  : training only. Holds the reference annotation. Grades the answer (by code, so grading is exact),
            gives a hint that does not reveal the answer, and after the retry comments on every error.
Reflector : training only. Reads the exchange between the two on a batch of texts, rewrites the
            instruction and chooses cases for the memory.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .config import Config
from .data import Item, Spec, split_sentences
from .instruction import check_instruction
from .llm import BaseLLM, LLMError, StopRun, Truncated
from .memory import Case, render_cases

# The reply format is the one thing the instruction does not control: the code must be able to read the answer.
FORMAT_EXTRACT = ('Reply with one JSON object and nothing else: {"relations": [{"head": "E#", "relation": '
                  '"<relation type>", "tail": "E#", "reason": "<one short sentence>"}]}. Refer to entities by their '
                  'ids. Use {"relations": []} when there is no relation.')
FORMAT_CLASSIFY = ('Reply with one JSON object and nothing else: {"labels": [{"pair": "P#", "relation": '
                   '"<relation type>", "reason": "<one short sentence>"}]}, with exactly one entry for every listed pair.')


# ------------------------------------------------------------ rendering

def mark_text(item: Item, only: set | None = None, by_type: bool = False) -> str:
    """The text with entity mentions written as [[mention|E3]] (or [[mention|type]]). Of overlapping
    mentions only the first, longest one is marked; the others still appear in the entity list."""
    spans = sorted(((start, end, entity) for entity in item.entities if only is None or entity.eid in only
                    for start, end in entity.spans), key=lambda row: (row[0], -(row[1] - row[0])))
    out, cursor = [], 0
    for start, end, entity in spans:
        if start < cursor:
            continue
        out.append(item.text[cursor:start])
        out.append(f"[[{item.text[start:end]}|{entity.label if by_type else entity.eid}]]")
        cursor = end
    out.append(item.text[cursor:])
    return "".join(out)


def entity_table(item: Item) -> str:
    return "\n".join(f"{e.eid} | {e.label} | {e.text}" for e in item.entities)


def name(item: Item, eid: str, with_id: bool = True) -> str:
    entity = item.entity(eid)
    if entity is None:
        return eid
    return (f'{eid} ' if with_id else "") + f'"{entity.text}" ({entity.label})'


def triple_text(item: Item, triple: tuple, with_id: bool = True) -> str:
    return f"{name(item, triple[0], with_id)} -[{triple[1]}]-> {name(item, triple[2], with_id)}"


def snippet(item: Item, eids: list[str], limit: int = 700) -> str:
    """The sentences from the first of these entities to the last, with only these entities marked by type."""
    positions = [span for eid in eids if item.entity(eid) for span in item.entity(eid).spans[:1]]
    if not positions:
        return item.text[:limit]
    low, high = min(start for start, _ in positions), max(end for _, end in positions)
    sentences = split_sentences(item.text) or [(0, len(item.text))]
    begin = max((start for start, end in sentences if start <= low), default=0)
    finish = min((end for start, end in sentences if end >= high), default=len(item.text))
    marked = mark_text(Item(item.item_id, item.group, item.text, item.entities), set(eids), by_type=True)
    # recompute the window on the marked text: offsets moved, so cut by the unmarked sentence strings
    head, tail = item.text[begin:low], item.text[high:finish]
    start = marked.find(head) if head else 0
    cut = marked[max(start, 0):]
    if tail and tail in cut:
        cut = cut[:cut.rfind(tail) + len(tail)]
    return " ".join(cut.split())[:limit]


def match_label(value, options) -> str:
    text = str(value or "").strip()
    for option in options:
        if option.lower() == text.lower():
            return option
    return text


def canonical(triple: tuple, symmetric: set) -> tuple:
    head, relation, tail = triple
    if relation in symmetric and int(tail[1:]) < int(head[1:]):
        return (tail, relation, head)
    return (head, relation, tail)


# -------------------------------------------------------------- records

@dataclass
class Answer:
    relations: list = field(default_factory=list)   # extract: [{"head", "relation", "tail", "reason"}]
    labels: dict = field(default_factory=dict)      # classify: pair id -> {"relation", "reason"}
    dropped: int = 0                                # entries the code discarded (unknown id, type not permitted)
    fallback: bool = False                          # the normal call ran into the output limit; answered by the fast setting

    def triples(self, symmetric: set) -> set:
        return {canonical((r["head"], r["relation"], r["tail"]), symmetric) for r in self.relations}

    def reason(self, triple: tuple, symmetric: set) -> str:
        return next((r["reason"] for r in self.relations
                     if canonical((r["head"], r["relation"], r["tail"]), symmetric) == triple), "")


@dataclass
class Error:
    kind: str                     # missed | spurious | direction | relation_type | wrong_label
    said: tuple | None            # (head, relation, tail) the Extractor reported
    reference: tuple | None       # (head, relation, tail) in the reference
    reason: str = ""              # the Extractor's reason for what it said
    pid: str = ""                 # classify: the pair
    status: str = ""              # after the hint: fixed | still wrong
    comment: str = ""             # the Verifier's comment
    xid: str = ""
    item_id: str = ""

    def ends(self) -> list[str]:
        triple = self.reference or self.said
        return [triple[0], triple[2]]


@dataclass
class Transcript:
    """What happened on one training text."""
    item: Item
    first: Answer
    errors: list
    hint: str = ""
    second: Answer | None = None
    new_errors: int = 0           # errors in the second answer that the first did not have

    def to_dict(self) -> dict:
        return {"item": self.item.item_id, "first": {"relations": self.first.relations, "labels": self.first.labels},
                "hint": self.hint,
                "second": ({"relations": self.second.relations, "labels": self.second.labels}
                           if self.second is not None else None),
                "new_errors_after_hint": self.new_errors,
                "errors": [{"id": e.xid, "kind": e.kind, "pair": e.pid, "said": e.said, "reference": e.reference,
                            "reason": e.reason, "status": e.status, "comment": e.comment} for e in self.errors]}


# ------------------------------------------------------------- Extractor

class Extractor:
    def __init__(self, llm: BaseLLM, spec: Spec, cfg: Config):
        self.llm, self.spec, self.cfg = llm, spec, cfg

    def answer(self, item: Item, instruction: str, cases: list[Case] | None = None,
               previous: Answer | None = None, feedback: str = "") -> Answer:
        extract = self.spec.task == "extract"
        system = instruction.strip() + "\n\n# Reply format\n" + (FORMAT_EXTRACT if extract else FORMAT_CLASSIFY)
        parts = []
        if cases:
            parts.append("## Solved cases from other texts of this dataset\n"
                         "(Entities are marked as [[mention|type]]. The cases show how the annotators decided; "
                         "the facts must come from the text below.)\n\n" + render_cases(cases))
        parts.append("## Text (entities are marked as [[mention|id]])\n" + mark_text(item))
        parts.append("## Entities (id | type | mention)\n" + entity_table(item))
        if not extract:
            parts.append("## Pairs to label (pair | head -> tail)\n" + "\n".join(
                f"{pid} | {name(item, head)} -> {name(item, tail)}" for pid, head, tail in item.pairs))
        if previous is not None:
            said = (previous.relations if extract else
                    [{"pair": pid, **value} for pid, value in previous.labels.items()])
            parts.append("## Your previous answer\n" + "\n".join(
                (f"{r['head']} -[{r['relation']}]-> {r['tail']}: {r['reason']}" if extract else
                 f"{r['pair']}: {r['relation']}: {r['reason']}") for r in said) or "(nothing)")
            parts.append("## Feedback from the grader\n" + feedback +
                         "\nGive your complete revised answer in the reply format, with a reason for each entry.")
        payload = {"task": self.spec.task, "pairs": [pid for pid, _, _ in item.pairs],
                   "labels": self.spec.relation_labels,
                   "legal": [(a.eid, self.spec.legal(a.label, b.label)[0], b.eid)
                             for a in item.entities[:4] for b in item.entities[:4]
                             if a is not b and self.spec.legal(a.label, b.label)][:2] if extract else []}
        fallback = False
        try:
            data = self.llm.complete("extractor", system, "\n\n".join(parts), payload)
        except Truncated:
            # The model used up the output limit (mostly on reasoning). Ask once more under the role
            # "extractor_fast", which GB_LLM_EXTRA_BODY_EXTRACTOR_FAST can set to no reasoning: a weaker
            # answer is better than none. Without that setting this is the same request and fails again.
            data = self.llm.complete("extractor_fast", system, "\n\n".join(parts), payload)
            fallback = True
        answer = self._parse(item, data)
        answer.fallback = fallback
        return answer

    def _parse(self, item: Item, data: dict) -> Answer:
        answer = Answer()
        if self.spec.task == "extract":
            seen = set()
            rows = data.get("relations")
            for row in rows if isinstance(rows, list) else []:
                if not isinstance(row, dict):
                    continue
                head = item.entity(str(row.get("head", "")).strip().upper())
                tail = item.entity(str(row.get("tail", "")).strip().upper())
                relation = match_label(row.get("relation", row.get("predicate")), self.spec.relation_labels)
                if (head is None or tail is None or head is tail
                        or relation not in self.spec.legal(head.label, tail.label)):
                    answer.dropped += 1       # unknown entity, or a type combination the dataset never records
                    continue
                key = canonical((head.eid, relation, tail.eid), self.spec.symmetric)
                if key not in seen:
                    seen.add(key)
                    answer.relations.append({"head": head.eid, "relation": relation, "tail": tail.eid,
                                             "reason": str(row.get("reason", "")).strip()})
        else:
            known = {pid for pid, _, _ in item.pairs}
            rows = data.get("labels")
            for row in rows if isinstance(rows, list) else []:
                if not isinstance(row, dict):
                    continue
                pid = str(row.get("pair", "")).strip().upper()
                relation = match_label(row.get("relation", row.get("label")), self.spec.relation_labels)
                if pid not in known or relation not in self.spec.relation_labels or pid in answer.labels:
                    answer.dropped += 1
                    continue
                answer.labels[pid] = {"relation": relation, "reason": str(row.get("reason", "")).strip()}
        return answer


# -------------------------------------------------------------- Verifier

VERIFIER_SYSTEM = (
    "You are the Verifier in a self-improving relation extraction system. You hold the reference annotation of a "
    "training text and have graded the Extractor's answer against it. For each numbered error, write one or two "
    "sentences for the Reflector, who will use them to improve the Extractor's instruction: say what in the text "
    "makes the reference answer right (or why the annotators did not record what the Extractor reported), and what "
    "the Extractor's reasoning got wrong.\n"
    "The reference is the standard the Extractor must learn to reproduce. Do not argue with it. When the text alone "
    "does not explain the reference, say that it looks like a convention of the annotators and state the convention "
    "as you infer it.\n"
    'Reply with one JSON object: {"comments": [{"error": "X#", "comment": "..."}]}, one entry per error.')


class Verifier:
    def __init__(self, llm: BaseLLM, spec: Spec, cfg: Config):
        self.llm, self.spec, self.cfg = llm, spec, cfg

    # -- grading: code only ----------------------------------------------
    def reference(self, item: Item) -> set:
        return {canonical(triple, self.spec.symmetric) for triple in item.relations}

    def grade(self, item: Item, answer: Answer) -> list[Error]:
        """Every difference between the answer and the reference."""
        errors: list[Error] = []
        if self.spec.task == "classify":
            for pid, head, tail in item.pairs:
                given = answer.labels.get(pid, {"relation": "", "reason": ""})
                if given["relation"] != item.labels[pid]:
                    errors.append(Error("wrong_label", (head, given["relation"] or "(no answer)", tail),
                                        (head, item.labels[pid], tail), given["reason"], pid))
            return errors
        symmetric = self.spec.symmetric
        gold, predicted = self.reference(item), answer.triples(symmetric)
        lost = sorted(gold - predicted)
        for said in sorted(predicted - gold):
            same = [g for g in lost if g[0] == said[0] and g[2] == said[2]]
            flipped = [g for g in lost if g[0] == said[2] and g[2] == said[0]]
            match = (same or flipped or [None])[0]
            if match is not None:
                lost.remove(match)
            kind = "relation_type" if same else "direction" if flipped else "spurious"
            errors.append(Error(kind, said, match, answer.reason(said, symmetric)))
        errors.extend(Error("missed", None, triple) for triple in lost)
        return errors

    def hint(self, item: Item, answer: Answer, errors: list[Error]) -> str:
        """Feedback that says where the answer is wrong without giving the reference answer."""
        if self.spec.task == "classify":
            wrong = [error.pid for error in errors]
            return (f"{len(item.pairs) - len(wrong)} of {len(item.pairs)} pairs are labelled as in the reference. "
                    f"Labelled differently in the reference: {', '.join(wrong)}. Choose again for those pairs and "
                    "keep the others.")
        lines = [f"{len(answer.relations) - sum(1 for e in errors if e.said)} of your {len(answer.relations)} "
                 "relations are in the reference."]
        spurious = [e for e in errors if e.kind == "spurious"]
        near = [e for e in errors if e.kind in ("direction", "relation_type")]
        missed = [e for e in errors if e.kind == "missed"]
        if spurious:
            lines.append("Not in the reference, in either direction: "
                         + "; ".join(f"{e.said[0]} -[{e.said[1]}]-> {e.said[2]}" for e in spurious) + ".")
        if near:
            lines.append("The reference does relate these two entities, but not as you reported (the direction or "
                         "the relation type differs): "
                         + "; ".join(f"{e.said[0]} -[{e.said[1]}]-> {e.said[2]}" for e in near) + ".")
        if missed:
            heads = sorted({e.reference[0] for e in missed}, key=lambda eid: int(eid[1:]))
            lines.append(f"The reference has {len(missed)} relation(s) you did not report. Their head entities: "
                         + ", ".join(name(item, eid) for eid in heads) + ".")
        lines.append("Revise your answer; keep what is right.")
        return "\n".join(lines)

    def settle(self, item: Item, errors: list[Error], second: Answer) -> int:
        """Mark every error of the first answer as fixed or still wrong; return the number of new errors."""
        after = self.grade(item, second)
        if self.spec.task == "classify":
            still = {error.pid for error in after}
            for error in errors:
                error.status = "still wrong" if error.pid in still else "fixed"
            return len(still - {error.pid for error in errors})
        predicted = second.triples(self.spec.symmetric)
        for error in errors:
            fixed = ((error.reference is None or error.reference in predicted)
                     and (error.said is None or error.said not in predicted))
            error.status = "fixed" if fixed else "still wrong"
        before = {(e.said, e.reference) for e in errors}
        known_said = {e.said for e in errors if e.said}
        known_reference = {e.reference for e in errors if e.reference}
        return sum(1 for e in after if (e.said, e.reference) not in before
                   and not (e.said in known_said or e.reference in known_reference))

    # -- comments: one model call ------------------------------------------
    def describe(self, item: Item, error: Error, with_id: bool = True) -> str:
        if error.kind == "wrong_label":
            return (f"{error.pid}: {name(item, error.said[0], with_id)} -> {name(item, error.said[2], with_id)} | "
                    f"Extractor: {error.said[1]}" + (f' ("{error.reason}")' if error.reason else "")
                    + f" | reference: {error.reference[1]}")
        if error.kind == "missed":
            return f"reference: {triple_text(item, error.reference, with_id)} | Extractor: did not report it"
        said = f"Extractor: {triple_text(item, error.said, with_id)}" + (f' ("{error.reason}")' if error.reason else "")
        if error.kind == "spurious":
            return said + " | reference: no relation between these two entities"
        return said + f" | reference: {triple_text(item, error.reference, with_id)}"

    def review(self, transcript: Transcript):
        """Ask for a comment on every error and store it on the error."""
        item, errors = transcript.item, transcript.errors
        if not errors:
            return
        lines = []
        for error in errors:
            after = f" | after a hint: {error.status}" if error.status else ""
            lines.append(f"{error.xid} | {error.kind} | {self.describe(item, error)}{after}")
        user = "\n\n".join(["## Text (entities are marked as [[mention|id]])\n" + mark_text(item),
                            "## Entities (id | type | mention)\n" + entity_table(item),
                            "## Errors\n" + "\n".join(lines)])
        data = self.llm.complete("verifier", VERIFIER_SYSTEM, user, {"errors": [e.xid for e in errors]})
        rows = data.get("comments")
        by_id = {str(row.get("error", "")).strip().upper(): str(row.get("comment", "")).strip()
                 for row in (rows if isinstance(rows, list) else []) if isinstance(row, dict)}
        for error in errors:
            error.comment = by_id.get(error.xid, "")


# ------------------------------------------------------------- Reflector

# Proportional error sampling for the evore Reflector.
READING = (
    "- The errors you are shown are a sample in proportion to the kinds of error in the batch; the batch summary "
    "and the table of relation types give the full counts. Weigh the kinds by those counts. In the table, a type "
    "with many reported and few right is being over-recorded and needs a statement of when NOT to record it; a "
    "type with many in the reference and few right is being missed.\n"
    "- A missed relation or a wrong direction or type that was \"fixed\" after the hint was within the Extractor's "
    "reach; one \"still wrong\" shows something the instruction does not yet say. Spurious relations carry no such "
    "mark, because the hint names them and they are always withdrawn: read the Extractor's reason to see what made "
    "it record them.\n"
)

LEARNED_CHARS = 4000     # aim for the part of the instruction that the Reflector writes (not enforced; the hard limit is in Config)

REFLECTOR_SYSTEM = (
    "You are the Reflector in a self-improving relation extraction system.\n"
    "An Extractor answers from an instruction (its whole prompt) and from a memory of solved cases. On a batch of "
    "training texts its answers were graded by a Verifier that holds the reference annotation. The Extractor got a "
    "hint that did not reveal the answers and answered again; then the Verifier commented on every error. You are "
    "given the current instruction and that exchange. You do two things.\n\n"
    "1. Revise the instruction so that the Extractor makes fewer of these mistakes on NEW texts of this dataset.\n"
    "- The revised instruction is tested on held-out texts and kept only if the score rises, so write what "
    "generalises: how the annotators of this dataset decide what to record, which direction and which relation type, "
    "and what they leave out. Never write facts about particular texts or entities.\n"
    "{reading}"
    "- Look for the pattern behind several errors before writing. Deal with the two or three patterns that cost the "
    "most in this batch and leave single odd errors alone (such an error can go to memory as a case). "
    "Over-reporting and under-reporting cost the same.\n"
    "- Take small steps: change at most {changes} statements in a round (a statement added, reworded, merged or "
    "deleted counts as one). The revision is accepted or rejected as a whole, so one harmful change loses the good "
    "ones made with it. Leave the rest of the instruction exactly as it is.\n"
    "- A batch is a small sample. Do not reverse or delete an existing statement on the strength of a few errors: "
    "narrow it or add the condition under which it holds, unless most of the errors of that kind contradict it.\n"
    "- You are told how the current instruction scores on the held-out texts, and what earlier rejected revisions "
    "did to precision and recall there. Use it: when precision is the weaker side the Extractor records too much, "
    "and a statement of the form 'also record ...' must be narrow to pay off; when a rejected revision lost recall, "
    "its restrictions cut true relations. Do not propose again what was rejected, and do not swing to its opposite.\n"
    "- Write tersely. A statement is one sentence, two at most: the situation, then what to record or to leave out. "
    "No examples or phrases quoted from texts (examples belong in the memory cases), no lists of synonyms, no "
    "explanation of why, and nothing that the lists of types already say.\n"
    "- The instruction is a working document with a fixed budget, not a log of everything seen so far. In every "
    "round, also revise what is already there: merge statements that overlap, tighten wording, correct a statement "
    "that this batch shows to be too broad or too narrow, and delete statements that are narrow, redundant or not "
    "working. A long instruction is read less carefully, so a statement you add should usually be paid for by "
    "shortening or deleting another. Text written in earlier rounds has no special standing.\n"
    "- Keep every entity type and relation type named in the instruction, and keep the list of permitted combinations "
    "if there is one. Put what would hold for any relation extraction dataset under the general method, and what is "
    "particular to this dataset under its conventions.\n"
    "- The two \"How to decide\" sections together should stay under {learned} characters, and the whole instruction "
    "must stay under {limit} characters. If nothing in this batch calls for a change, return the instruction "
    "unchanged.\n\n"
    "2. Choose errors to store in memory as solved cases (at most {cases}). A case is shown to the Extractor when "
    "a similar text comes up. Choose errors that illustrate a boundary better than a rule can state it, and give "
    "each a one-sentence lesson. Use an empty list when none is worth keeping.\n\n"
    'Reply with one JSON object: {{"analysis": "<what kinds of mistake you see and why they happen, in a few sentences>", '
    '"changes": [{{"change": "<what you added, reworded, merged or deleted in the instruction>", '
    '"why": "<which errors it addresses, or why the old text had to go>"}}], '
    '"instruction": "<the complete revised instruction>", '
    '"cases": [{{"error": "X#", "lesson": "<one sentence>"}}]}}')


REPAIR_SYSTEM = (
    "You edit the instruction (the whole prompt) of a relation extraction system. The draft you are given cannot "
    "be used: {problem}.\nReturn it corrected. To shorten it: merge statements that overlap, state each convention "
    "once, cut examples and wording that add nothing, and drop the statements least likely to matter on new texts. "
    "Do not add new content. Keep the section headings, every entity type and relation type, and the list of "
    "permitted combinations if there is one. The result must have at most {target} characters; the draft has {length}.\n"
    'Reply with one JSON object: {{"instruction": "<the complete corrected instruction>"}}')


class Reflector:
    def __init__(self, llm: BaseLLM, spec: Spec, cfg: Config, verifier: Verifier):
        self.llm, self.spec, self.cfg, self.verifier = llm, spec, cfg, verifier

    def _repair(self, text: str, problem: str) -> str:
        """One more call that brings an unusable rewrite (mostly: too long) back within the rules."""
        system = REPAIR_SYSTEM.format(problem=problem, target=int(self.cfg.max_instruction_chars * 0.9), length=len(text))
        try:
            data = self.llm.complete("reflector", system, "## Draft instruction\n" + text,
                                     {"instruction": text, "errors": []})
        except StopRun:
            raise
        except LLMError:
            return text
        return str(data.get("instruction", "")).strip() or text

    def _shown(self, transcripts: list[Transcript]) -> list[tuple[Transcript, Error]]:
        """Sample errors in proportion to their frequency in this batch."""
        rows = [(t, e) for t in transcripts for e in t.errors]
        number = lambda row: int(row[1].xid[1:])
        limit = self.cfg.max_errors_shown
        if len(rows) <= limit:
            return sorted(rows, key=number)
        groups: dict[str, list] = {}
        for row in rows:
            groups.setdefault(row[1].kind, []).append(row)
        quota = {kind: max(min(len(group), 2), round(limit * len(group) / len(rows))) for kind, group in groups.items()}
        while sum(quota.values()) > limit:
            quota[max(quota, key=quota.get)] -= 1
        picked = []
        for kind, group in groups.items():
            if kind == "spurious":
                # no information in the status: spread over the relation types as they occur, and over the texts
                count: dict[str, int] = {}
                for row in group:
                    count[row[1].said[1]] = count.get(row[1].said[1], 0) + 1
                group.sort(key=lambda row: (-count[row[1].said[1]], row[1].said[1], number(row)))
                stride = len(group) / quota[kind]
                picked += [group[int(index * stride)] for index in range(quota[kind])]
            else:
                group.sort(key=lambda row: (row[1].status == "fixed", number(row)))
                picked += group[:quota[kind]]
        return sorted(picked, key=number)

    @staticmethod
    def _relation_table(batch_score: dict) -> str:
        """Per relation type: reported, right, in the reference (first answers of the batch)."""
        per = batch_score.get("per_relation")
        if not isinstance(per, dict) or not per:
            return ""
        rows = sorted(per.items(), key=lambda kv: -(kv[1].get("predicted", 0) - kv[1].get("tp", 0)))
        return "\n".join(f"{label} | {row.get('predicted', 0)} | {row.get('tp', 0)} | {row.get('gold', 0)}"
                         for label, row in rows)

    @staticmethod
    def _held_out(before, after) -> str:
        """What a tested revision did on the held-out texts, in words."""
        if not isinstance(before, dict) or not isinstance(after, dict):
            return ""
        if "precision" in before and "precision" in after:
            return (f"precision {before['precision']:.3f} -> {after['precision']:.3f}, "
                    f"recall {before['recall']:.3f} -> {after['recall']:.3f}, "
                    f"relations reported {before.get('predicted')} -> {after.get('predicted')} "
                    f"(the reference has {after.get('gold')})")
        return f"{before.get('metric', 'score')} {before.get('score')} -> {after.get('score')}"

    def propose(self, instruction: str, transcripts: list[Transcript], batch_score: dict,
                rejected: list[dict], base: dict | None = None, valid_of: dict | None = None) -> dict:
        """{"analysis", "changes", "instruction", "cases": [(Transcript, Error, lesson)]}."""
        shown = self._shown(transcripts)
        total = sum(len(t.errors) for t in transcripts)
        everything = [e for t in transcripts for e in t.errors]
        others = [e for e in everything if e.kind != "spurious"]
        fixed = sum(1 for e in others if e.status == "fixed")
        kinds: dict[str, int] = {}
        for t in transcripts:
            for e in t.errors:
                kinds[e.kind] = kinds.get(e.kind, 0) + 1
        summary = (f"{len(transcripts)} texts. Score of the first answers: {batch_score.get('summary', '')}. "
                   f"{total} errors ({', '.join(f'{count} {kind}' for kind, count in sorted(kinds.items()))}); "
                   f"of the {len(others)} that are not spurious relations, {fixed} were fixed after the hint.")
        table = self._relation_table(batch_score)
        blocks = []
        for transcript, error in shown:
            item = transcript.item
            lines = [f"{error.xid} | {error.kind}" + (f" | {error.status} after the hint"
                                                      if error.status and error.kind != "spurious"
                                                      else ""),
                     f"  Text: {snippet(item, error.ends())}",
                     f"  {self.verifier.describe(item, error, with_id=False)}"]
            if error.comment:
                lines.append(f"  Verifier: {error.comment}")
            blocks.append("\n".join(lines))
        learned = len(instruction) - instruction.find("# How to decide") if "# How to decide" in instruction else 0
        parts = [f"## Current instruction ({len(instruction)} characters, of which the \"How to decide\" sections "
                 f"{learned}; the limit for the whole is {self.cfg.max_instruction_chars})\n" + instruction,
                 "## This batch\n" + summary,
                 *(["## Relation types in this batch (type | reported | right | in the reference)\n" + table]
                   if table else []),
                 f"## Errors ({len(shown)} of {total} shown; entities are marked as [[mention|type]])\n\n"
                 + "\n\n".join(blocks)]
        if isinstance(base, dict) and base.get("summary"):
            parts.append("## Held-out score of the current instruction\n" + str(base["summary"]))
        if rejected:
            rows = []
            for row in rejected[-3:]:
                before = row.get("base") or (valid_of or {}).get(row.get("based_on"))
                effect = self._held_out(before, row.get("valid"))
                lines = "- " + (f"Effect on the held-out texts: {effect}.\n  " if effect else "")
                rows.append(lines + "Changes: "
                            + " | ".join(str(change.get("change", ""))[:300] for change in row.get("changes", [])[:6]))
            parts.append("## Earlier revisions that were tested on the held-out texts and rejected (latest last)\n"
                         + "\n".join(rows))
        system = REFLECTOR_SYSTEM.format(limit=self.cfg.max_instruction_chars, cases=self.cfg.max_cases_per_step,
                                         learned=LEARNED_CHARS, changes=self.cfg.max_changes_per_step,
                                         reading=READING)
        data = self.llm.complete("reflector", system, "\n\n".join(parts),
                                 {"instruction": instruction, "errors": [error.xid for _, error in shown]})
        by_id = {error.xid: (transcript, error) for transcript, error in shown}
        cases = []
        rows = data.get("cases")
        for row in (rows if isinstance(rows, list) else [])[:self.cfg.max_cases_per_step]:
            if isinstance(row, dict) and str(row.get("error", "")).strip().upper() in by_id:
                transcript, error = by_id[str(row["error"]).strip().upper()]
                cases.append((transcript, error, str(row.get("lesson", "")).strip()))
        changes = [row for row in data.get("changes", []) if isinstance(row, dict)] \
            if isinstance(data.get("changes"), list) else []
        text, repairs = str(data.get("instruction", "")).strip(), 0
        while text and repairs < 2:
            problem = check_instruction(text, self.spec, self.cfg.max_instruction_chars)
            if not problem:
                break
            text, repairs = self._repair(text, problem), repairs + 1
        return {"analysis": str(data.get("analysis", "")).strip(), "changes": changes,
                "instruction": text, "cases": cases, "repairs": repairs}

    def make_case(self, transcript: Transcript, error: Error, lesson: str, step: int) -> Case:
        item = transcript.item
        ends = error.ends()
        if error.kind == "wrong_label":
            reference = f"{name(item, ends[0], False)} -> {name(item, ends[1], False)}: {error.reference[1]}"
            mistake = error.said[1]
        elif error.reference is not None:
            reference = triple_text(item, error.reference, with_id=False)
            mistake = triple_text(item, error.said, with_id=False) if error.said else "reported no relation here"
        else:
            reference = f"no relation between {name(item, ends[0], False)} and {name(item, ends[1], False)}"
            mistake = triple_text(item, error.said, with_id=False)
        types = sorted({item.entity(eid).label for eid in ends if item.entity(eid)})
        return Case("", item.item_id, item.group, snippet(item, ends), reference, mistake, lesson, types, step)


# ------------------------------------------------------------------ mock

def mock_handler(role: str, payload: dict | None) -> dict:
    """Stands in for the model in offline tests: fixed, meaningless answers in the right format."""
    payload = payload or {}
    if role == "extractor":
        if payload.get("task") == "classify":
            return {"labels": [{"pair": pid, "relation": payload["labels"][0], "reason": "mock"}
                               for pid in payload.get("pairs", [])]}
        return {"relations": [{"head": h, "relation": r, "tail": t, "reason": "mock"} for h, r, t in payload.get("legal", [])]}
    if role == "verifier":
        return {"comments": [{"error": xid, "comment": "mock comment"} for xid in payload.get("errors", [])]}
    if role == "reflector":
        errors = payload.get("errors", [])
        return {"analysis": "mock analysis", "changes": [{"change": "added a mock note", "why": "mock"}],
                "instruction": payload.get("instruction", "") + f"\n- (mock) note after {len(errors)} errors",
                "cases": [{"error": errors[0], "lesson": "mock lesson"}] if errors else []}
    return {}
