"""One input format for every dataset, and the corpus loaders.

An Item is a text (an abstract, a paragraph or a sentence) with its entities. Two task forms:
  extract  : the answer is the set of relations between the entities;
  classify : the item lists entity pairs, and the answer is one label per pair.

Every loader returns {"pool": [...], "test": [...]}. "pool" is what training may use (it is split into
update and validation items in train.py); "test" is never used in training. Where a dataset's own test
labels are not public, its development set is the test set here.
"""
from __future__ import annotations

import csv
import json
import os
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

# Keep external corpora outside the published source tree.
DATA_ROOT = Path(os.environ.get("EVORE_DATA_ROOT") or Path(__file__).resolve().parents[2]).expanduser()
SPEC_DIR = Path(__file__).resolve().parents[1] / "specs"


@dataclass
class Entity:
    eid: str
    text: str
    label: str
    spans: list            # [(start, end)], character offsets in Item.text, end exclusive


@dataclass
class Item:
    item_id: str
    group: str             # the source document; items of one document stay on one side of a split
    text: str
    entities: list
    relations: set = field(default_factory=set)    # extract: {(head eid, relation, tail eid)}
    pairs: list = field(default_factory=list)      # classify: [(pair id, head eid, tail eid)]
    labels: dict = field(default_factory=dict)     # classify: pair id -> label

    def entity(self, eid: str) -> Entity | None:
        return next((entity for entity in self.entities if entity.eid == eid), None)


# ---------------------------------------------------------------- helpers

_ABBREVIATIONS = {"e.g", "i.e", "vs", "al", "fig", "figs", "sp", "spp", "subsp", "cf", "ca", "approx", "dr", "st"}
_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])|\n+")


def split_sentences(text: str) -> list[tuple[int, int]]:
    """(start, end) of every sentence, end exclusive. A light rule-based splitter, used only to cut
    snippets and to compare texts; no dataset is scored by sentence."""
    spans, start = [], 0
    for match in _BOUNDARY.finditer(text):
        if "\n" not in match.group():
            words = text[start:match.start()].split()
            token = words[-1].rstrip(".!?").lstrip("([").lower() if words else ""
            if text[match.start() - 1] == "." and (token in _ABBREVIATIONS or (len(token) == 1 and token.isalpha())):
                continue
        if match.start() > start:
            spans.append((start, match.start()))
        start = match.end()
    if start < len(text):
        spans.append((start, len(text)))
    return spans


def _number(entities: list[Entity]) -> dict:
    """Give the entities ids E1, E2, ... in text order. Returns {old key: eid} for keys stored in .eid."""
    entities.sort(key=lambda entity: (min(entity.spans), entity.label))
    renamed = {}
    for index, entity in enumerate(entities, 1):
        renamed[entity.eid] = f"E{index}"
        entity.eid = f"E{index}"
    return renamed


def split_by_group(items: list[Item], fraction: float, seed: int) -> tuple[list[Item], list[Item]]:
    """(rest, held out): `fraction` of the groups, chosen by a seeded shuffle, goes to the second list."""
    groups = sorted({item.group for item in items})
    random.Random(seed).shuffle(groups)
    held = set(groups[:round(len(groups) * fraction)])
    return [item for item in items if item.group not in held], [item for item in items if item.group in held]


# ---------------------------------------------------------------- loaders

def _gutbrainie_file(path: Path) -> list[Item]:
    with open(path, encoding="utf-8") as handle:
        raw = json.load(handle)
    items = []
    for doc_id, article in raw.items():
        meta = article.get("metadata", article)
        title, abstract = meta.get("title") or "", meta.get("abstract") or ""
        text = title + "\n" + abstract
        offset = {"title": 0, "abstract": len(title) + 1}
        nodes: dict[tuple, Entity] = {}        # relations are scored between (text, label), not single mentions
        for e in article.get("entities", []):
            start = offset[str(e["location"])] + int(e["start_idx"])
            end = offset[str(e["location"])] + int(e["end_idx"]) + 1
            key = (str(e["text_span"]), str(e["label"]))
            nodes.setdefault(key, Entity(key, key[0], key[1], [])).spans.append((start, end))
        entities = list(nodes.values())
        renamed = _number(entities)
        relations = set()
        for r in article.get("mention_level_relations", article.get("relations", [])):
            head = renamed.get((str(r["subject_text_span"]), str(r["subject_label"])))
            tail = renamed.get((str(r["object_text_span"]), str(r["object_label"])))
            if head and tail:
                relations.add((head, str(r["predicate"]), tail))
        items.append(Item(str(doc_id), str(doc_id), text, entities, relations))
    return items


def load_gutbrainie() -> dict:
    root = DATA_ROOT / "GutBrainIE_2026/Full_Collection_2026/Annotations"
    return {"pool": _gutbrainie_file(root / "Train/gold_quality/json_format/train_gold.json"),
            "test": _gutbrainie_file(root / "Dev/json_format/dev.json")}    # the official test labels are not public


def _dimbre_file(path: Path) -> list[Item]:
    items = []
    with open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    for row in rows:
        starts, ends, lines, cursor = [], [], [], 0
        for tokens in row["sentences"]:
            for index, token in enumerate(tokens):
                cursor += 1 if index else 0
                starts.append(cursor)
                cursor += len(token)
                ends.append(cursor)
            lines.append(" ".join(tokens))
            cursor += 1
        text = "\n".join(lines)
        by_span, entities = {}, []
        for sentence in row["ner"]:
            for first, last, label in sentence:
                entity = Entity((first, last), text[starts[first]:ends[last]], str(label), [(starts[first], ends[last])])
                if (first, last) not in by_span:
                    by_span[(first, last)] = entity
                    entities.append(entity)
        renamed = _number(entities)
        relations = set()
        for sentence in row["relations"]:
            for r in sentence:
                head, tail = renamed.get((r[0], r[1])), renamed.get((r[2], r[3]))
                if head and tail:
                    relations.add((head, str(r[4]), tail))
        items.append(Item(str(row["doc_key"]), str(row["doc_key"]), text, entities, relations))
    return items


def load_dimbre() -> dict:
    root = DATA_ROOT / "DiMB-RE/data/DiMB-RE/ner_reduced_v6.1_trg_abs"
    return {"pool": _dimbre_file(root / "train.json") + _dimbre_file(root / "dev.json"),
            "test": _dimbre_file(root / "test.json")}


def _midred_file(path: Path, tag: str) -> list[Item]:
    items = []
    with open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    for number, row in enumerate(rows):
        tokens, starts, ends, cursor = row["text"], [], [], 0
        for index, token in enumerate(tokens):
            cursor += 1 if index else 0
            starts.append(cursor)
            cursor += len(token)
            ends.append(cursor)
        text = " ".join(tokens)
        entities, seen = [], set()
        for first, last, label, _ in row["entities"]:
            if (first, last) not in seen:
                seen.add((first, last))
                entities.append(Entity((first, last), text[starts[first]:ends[last]], str(label),
                                       [(starts[first], ends[last])]))
        renamed = _number(entities)
        relations = set()
        for r in row["relations"]:
            head, tail = renamed.get((r[0], r[1])), renamed.get((r[2], r[3]))
            if head and tail and str(r[4]) != "no relation":     # "no relation" is the absence of a relation
                relations.add((head, str(r[4]), tail))
        items.append(Item(f"{tag}{number:05d}", str(row["pmid"]), text, entities, relations))
    return items


def load_midred() -> dict:
    root = DATA_ROOT / "MiDRED"
    return {"pool": _midred_file(root / "decrypted_train.json", "tr") + _midred_file(root / "decrypted_dev.json", "dv"),
            "test": _midred_file(root / "decrypted_test.json", "te")}


def _pair_items(rows: list[dict], prefix: str) -> list[Item]:
    """Items for the pair-classification datasets. `rows`: {"group", "text", "label", "a": (start, end,
    text, type), "b": (...)}, one row per annotated pair; rows with the same group and text form one item."""
    grouped: dict[tuple, list[dict]] = {}
    for row in rows:
        grouped.setdefault((row["group"], row["text"]), []).append(row)
    items = []
    for number, ((group, text), members) in enumerate(sorted(grouped.items()), 1):
        nodes: dict[tuple, Entity] = {}
        for row in members:
            for start, end, surface, label in (row["a"], row["b"]):
                nodes.setdefault((start, end, label), Entity((start, end, label), surface, label, [(start, end)]))
        entities = list(nodes.values())
        renamed = _number(entities)
        item = Item(f"{prefix}{number:04d}", group, text, entities)
        seen = set()
        for row in members:
            key = (renamed[(row["a"][0], row["a"][1], row["a"][3])], renamed[(row["b"][0], row["b"][1], row["b"][3])])
            if key in seen:
                continue                              # the same pair listed twice: the first label stands
            seen.add(key)
            pid = f"P{len(item.pairs) + 1}"
            item.pairs.append((pid, key[0], key[1]))
            item.labels[pid] = row["label"]
        items.append(item)
    return items


def load_microbiorel(test_fraction: float = 0.2, seed: int = 13) -> dict:
    """The released train / dev / test files split by entity pair, so one paragraph is on several sides.
    Here the three files are merged and split again by paragraph."""
    csv.field_size_limit(10 ** 9)
    rows = []
    for name in ("train_df", "dev_df", "test_df"):
        with open(DATA_ROOT / f"MicrobioRel-cur/unmasked_data/{name}.csv", encoding="utf-8") as handle:
            for r in csv.DictReader(handle):
                text = r["original_text"]
                ends = []
                for side in ("from", "to"):
                    start, end = int(float(r[f"{side}_entity_start"])), int(float(r[f"{side}_entity_end"]))
                    ends.append((start, end, text[start:end], r[f"{side}_entity_label"]))
                rows.append({"group": text, "text": text, "label": r["relation_type"], "a": ends[0], "b": ends[1]})
    items = _pair_items(rows, "MR")
    for item in items:
        item.group = item.item_id                 # a paragraph is its own document
    pool, test = split_by_group(items, test_fraction, seed)
    return {"pool": pool, "test": test}


def _recode_file(path: Path, prefix: str) -> list[Item]:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            r = json.loads(line)
            ends = []
            for node in ("Node1", "Node2"):
                start = int(r[f"{node}_offset"])
                ends.append((start, start + int(r[f"{node}_length"]), r[f"{node}_str"], r[f"{node}_type"]))
            rows.append({"group": r["pmc_id"], "text": r["original_text"], "label": r.get("type", ""),
                         "a": ends[0], "b": ends[1]})
    return _pair_items(rows, prefix)


def load_recode() -> dict:
    root = DATA_ROOT / "RECoDe"
    return {"pool": _recode_file(root / "train.jsonl", "RT"),
            "test": _recode_file(root / "val.jsonl", "RV")}       # the official test labels are not public


def _biored_file(path: Path) -> list[Item]:
    """BioRED annotates relations between concepts (database identifiers), not between single mentions:
    all mentions with one identifier form one entity. A mention carrying several identifiers belongs to
    each of them; a mention without an identifier is an entity of its own and takes part in no relation."""
    with open(path, encoding="utf-8") as handle:
        raw = json.load(handle)
    items = []
    for doc in raw["documents"]:
        text = ""
        for passage in doc["passages"]:
            text = text.ljust(int(passage["offset"]), "\n") + passage["text"]
        nodes: dict[tuple, Entity] = {}
        for passage in doc["passages"]:
            for a in passage["annotations"]:
                label = str(a["infons"]["type"])
                spans = [(int(l["offset"]), int(l["offset"]) + int(l["length"])) for l in a["locations"]]
                identifiers = [i.strip() for i in str(a["infons"].get("identifier") or "-").split(",")]
                for identifier in identifiers:
                    key = (identifier,) if identifier not in ("", "-") else ("-", str(a["text"]), label)
                    surface = text[spans[0][0]:spans[0][1]]
                    nodes.setdefault(key, Entity(key, surface, label, [])).spans.extend(spans)
        entities = list(nodes.values())
        renamed = _number(entities)
        relations = set()
        for r in doc["relations"]:
            head, tail = renamed.get((str(r["infons"]["entity1"]),)), renamed.get((str(r["infons"]["entity2"]),))
            if head and tail and head != tail:
                relations.add((head, str(r["infons"]["type"]), tail))
        items.append(Item(str(doc["id"]), str(doc["id"]), text, entities, relations))
    return items


def load_biored() -> dict:
    root = DATA_ROOT / "BioRED/BioRED"
    return {"pool": _biored_file(root / "Train.BioC.JSON") + _biored_file(root / "Dev.BioC.JSON"),
            "test": _biored_file(root / "Test.BioC.JSON")}


def _midred_pair_file(path: Path, prefix: str) -> list[Item]:
    """MiDRED as its paper evaluates it: one row per annotated entity pair, "no relation" being a label."""
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            tokens, starts, ends, cursor = row["text"], [], [], 0
            for index, token in enumerate(tokens):
                cursor += 1 if index else 0
                starts.append(cursor)
                cursor += len(token)
                ends.append(cursor)
            text = " ".join(tokens)
            kinds = {(first, last): str(label) for first, last, label, _ in row["entities"]}
            for h0, h1, t0, t1, label in row["relations"]:
                if (h0, h1) not in kinds or (t0, t1) not in kinds:
                    continue
                sides = [(starts[a], ends[b], text[starts[a]:ends[b]], kinds[(a, b)]) for a, b in ((h0, h1), (t0, t1))]
                rows.append({"group": str(row["pmid"]), "text": text, "label": str(label), "a": sides[0], "b": sides[1]})
    return _pair_items(rows, prefix)


def load_midred_pairs() -> dict:
    root = DATA_ROOT / "MiDRED"
    return {"pool": _midred_pair_file(root / "decrypted_train.json", "MPT") + _midred_pair_file(root / "decrypted_dev.json", "MPD"),
            "test": _midred_pair_file(root / "decrypted_test.json", "MPE")}


# How each dataset's texts are divided here (written into the training record of every run).
SPLIT_NOTES = {
    "gutbrainie": (
        "The training pool uses 639 Train Gold abstracts. Evaluation uses the 80 Dev abstracts because the "
        "official test labels are unavailable. Mentions with the same text and type form a single entity."
    ),
    "dimbre": (
        "The training pool combines train and dev (128 abstracts). The test set contains 37 abstracts. "
        "Scoring includes both within-sentence and cross-sentence relations."
    ),
    "midred": (
        "The training pool combines train and dev (4,531 sentences). The test set contains 679 sentences. "
        "Pairs labeled 'no relation' and unlabeled pairs both count as negatives."
    ),
    "midred_pairs": (
        "Only sentences with annotated pairs are included. The four labels include 'no relation'. "
        "The training pool combines train and dev. The official test file has 500 pair annotations, "
        "yielding 491 distinct pairs after deduplication."
    ),
    "microbiorel": (
        "The original files split pairs from the same paragraph across partitions. EvoRE merges the files "
        "and splits by paragraph with seed 13. The training pool contains 191 paragraphs (80%) and the test "
        "set contains 48 (20%). This differs from the published split."
    ),
    "recode": (
        "The training pool uses train (352 sentences, 1,496 pairs). Evaluation uses val "
        "(374 sentences, 1,393 pairs) because the official test labels are unavailable."
    ),
    "biored": (
        "The training pool combines Train and Dev (500 abstracts). Evaluation uses Test (100 abstracts). "
        "Mentions with the same concept identifier form a single entity. Relations are undirected."
    ),
}

LOADERS = {"gutbrainie": load_gutbrainie, "dimbre": load_dimbre, "midred": load_midred,
           "midred_pairs": load_midred_pairs,
           "microbiorel": load_microbiorel, "recode": load_recode, "biored": load_biored}


# ------------------------------------------------------------------ specs

class Spec:
    """What a dataset gives besides its texts: the task form, the labels and, for extraction, which
    relation types are permitted between which entity types."""

    def __init__(self, raw: dict):
        self.raw = raw
        self.name: str = raw["name"]
        self.task: str = raw["task"]                    # extract | classify
        self.unit: str = raw.get("unit", "text")        # abstract | paragraph | sentence
        self.about: str = raw.get("about", "")
        self.entity_types: list[dict] = raw["entity_types"]
        self.relations: list[dict] = raw["relations"]
        self.relation_labels: list[str] = [r["label"] for r in self.relations]
        self.symmetric: set[str] = {r["label"] for r in self.relations if r.get("symmetric")}
        self.combinations: list[dict] = raw.get("combinations", [])
        self._legal: dict = {}

    @classmethod
    def load(cls, dataset: str) -> "Spec":
        with open(SPEC_DIR / f"{dataset}.json", encoding="utf-8") as handle:
            return cls(json.load(handle))

    def legal(self, head_label: str, tail_label: str) -> tuple[str, ...]:
        """Relation types permitted from a head of one type to a tail of another (extraction only)."""
        key = (head_label, tail_label)
        if key not in self._legal:
            found: list[str] = []
            for combo in self.combinations:
                if (("*" in combo["head"] or head_label in combo["head"])
                        and ("*" in combo["tail"] or tail_label in combo["tail"])):
                    found.extend(label for label in combo["relations"] if label not in found)
            self._legal[key] = tuple(found)
        return self._legal[key]


def load_dataset(dataset: str) -> tuple[Spec, dict]:
    if dataset not in LOADERS:
        raise ValueError(f"unknown dataset {dataset!r}; known: {', '.join(LOADERS)}")
    return Spec.load(dataset), LOADERS[dataset]()
