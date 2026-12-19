"""Synthetic NER corpus generation.

Sentences are built from templates with PERSON / ORG / LOC slots.
Train and test entity inventories are disjoint, so test performance
measures generalisation from capitalisation / context features rather
than memorising specific names.  All data is synthetic and labelled as
such; it is not a substitute for a real annotated corpus.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

TAGS = ["O", "B-PERSON", "I-PERSON", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]
ENTITY_TYPES = ["PERSON", "ORG", "LOC"]

_FIRST_TRAIN = ["Alice", "Brian", "Carmen", "David", "Elena", "Farid", "Grace",
                "Henrik", "Ingrid", "James", "Keiko", "Liam", "Maria", "Noah",
                "Olga", "Priya", "Rosa", "Stefan", "Tara", "Victor"]
_LAST_TRAIN = ["Anderson", "Brown", "Costa", "Dubois", "Evans", "Fischer",
               "Garcia", "Hassan", "Ivanov", "Johnson", "Kim", "Lopez",
               "Muller", "Novak", "Osei", "Patel", "Rossi", "Smith",
               "Tanaka", "Weber"]
_FIRST_TEST = ["Amara", "Bruno", "Clara", "Dmitri", "Esme", "Felix", "Greta",
               "Hiro", "Ines", "Jonas", "Kira", "Lucas", "Mina", "Nils",
               "Opal", "Pablo", "Ruth", "Silas", "Tomas", "Uma"]
_LAST_TEST = ["Adeyemi", "Berg", "Conti", "Dvorak", "Ellis", "Fontaine",
              "Greco", "Haugen", "Ibarra", "Jensen", "Kovac", "Lindqvist",
              "Marsh", "Nagy", "Ortiz", "Pillai", "Quinn", "Rivas",
              "Sato", "Toth"]
_ORG_TRAIN = ["Acme Labs", "Northwind Traders", "Bluepeak Systems",
              "Helios Energy", "Quantum Works", "Silverline Bank",
              "Atlas Robotics", "Cedar Health", "Nova Media",
              "Pinnacle Foods", "Orbit Airlines", "Vertex Software"]
_ORG_TEST = ["Cobalt Dynamics", "Fernwood Capital", "Glacier Mining",
             "Harbor Logistics", "Ionwave Telecom", "Juniper Retail",
             "Kestrel Aerospace", "Lumen Studios", "Marble Insurance",
             "Nimbus Cloud", "Onyx Security", "Pioneer Rail"]
_LOC_TRAIN = ["Berlin", "Chicago", "Denver", "Lisbon", "Madrid", "Nairobi",
              "Oslo", "Paris", "Quebec", "Rome", "Seoul", "Toronto",
              "Vienna", "Warsaw", "Zurich", "New York", "San Jose",
              "Cape Town"]
_LOC_TEST = ["Amsterdam", "Boston", "Cairo", "Dublin", "Edinburgh", "Florence",
             "Geneva", "Helsinki", "Istanbul", "Jakarta", "Kyoto", "Lima",
             "Montreal", "Naples", "Ottawa", "Porto", "Riga", "Sydney",
             "Portland", "Buenos Aires"]

# Templates: list of (text, entity_type_or_None) segments.  Entity text is
# inserted for typed segments; plain segments are split on whitespace.
_TEMPLATES = [
    [("", "PERSON"), ("joined", None), ("", "ORG"), ("in", None), ("", "LOC"), (".", None)],
    [("", "PERSON"), ("moved to", None), ("", "LOC"), ("to work for", None), ("", "ORG"), (".", None)],
    [("", "ORG"), ("opened a new office in", None), ("", "LOC"), (", led by", None), ("", "PERSON"), (".", None)],
    [("Yesterday ,", None), ("", "PERSON"), ("visited", None), ("", "LOC"), ("for a conference .", None)],
    [("", "PERSON"), ("and the team at", None), ("", "ORG"), ("announced a partnership .", None)],
    [("The mayor of", None), ("", "LOC"), ("met", None), ("", "PERSON"), ("on Tuesday .", None)],
    [("", "ORG"), ("hired", None), ("", "PERSON"), ("as chief engineer .", None)],
    [("Flights from", None), ("", "LOC"), ("were delayed by the storm .", None)],
    [("", "PERSON"), ("presented the quarterly report to investors .", None)],
    [("Shares of", None), ("", "ORG"), ("rose after the earnings call .", None)],
    [("She travelled to", None), ("", "LOC"), ("with", None), ("", "PERSON"), ("last spring .", None)],
    [("", "PERSON"), ("founded", None), ("", "ORG"), ("five years ago .", None)],
    [("The committee thanked", None), ("", "PERSON"), ("for the detailed review .", None)],
    [("A new museum opened in", None), ("", "LOC"), ("near the river .", None)],
    [("", "ORG"), ("expanded its campus in", None), ("", "LOC"), ("this year .", None)],
    [("According to", None), ("", "PERSON"), (", sales in", None), ("", "LOC"), ("grew quickly .", None)],
]


@dataclass
class Example:
    tokens: list[str]
    tags: list[str]


def _inventories(split: str) -> dict[str, list[str]]:
    if split == "train":
        persons = [f"{f} {l}" for f in _FIRST_TRAIN for l in _LAST_TRAIN]
        return {"PERSON": persons, "ORG": _ORG_TRAIN, "LOC": _LOC_TRAIN}
    persons = [f"{f} {l}" for f in _FIRST_TEST for l in _LAST_TEST]
    return {"PERSON": persons, "ORG": _ORG_TEST, "LOC": _LOC_TEST}


def generate_corpus(n: int = 600, split: str = "train", seed: int = 42) -> list[Example]:
    """Generate ``n`` BIO-tagged synthetic sentences for a split."""
    rng = random.Random(seed if split == "train" else seed + 1000)
    inv = _inventories(split)
    examples: list[Example] = []
    for _ in range(n):
        template = rng.choice(_TEMPLATES)
        tokens: list[str] = []
        tags: list[str] = []
        for text, etype in template:
            if etype is None:
                words = text.split()
                tokens.extend(words)
                tags.extend(["O"] * len(words))
            else:
                words = rng.choice(inv[etype]).split()
                tokens.extend(words)
                tags.append(f"B-{etype}")
                tags.extend([f"I-{etype}"] * (len(words) - 1))
        examples.append(Example(tokens, tags))
    return examples


def build_gazetteer(examples: list[Example]) -> dict[str, set[str]]:
    """Map lowercased token -> entity types seen in training data."""
    gaz: dict[str, set[str]] = {}
    for ex in examples:
        for tok, tag in zip(ex.tokens, ex.tags):
            if tag != "O":
                gaz.setdefault(tok.lower(), set()).add(tag.split("-", 1)[1])
    return gaz


def extract_entities(tags: list[str]) -> list[tuple[str, int, int]]:
    """Return (type, start, end_exclusive) spans from BIO tags."""
    spans, start, current = [], None, None
    for i, tag in enumerate(tags + ["O"]):
        if tag.startswith("B-") or tag == "O":
            if current is not None:
                spans.append((current, start, i))
            current = tag[2:] if tag.startswith("B-") else None
            start = i if current else None
        elif tag.startswith("I-") and current != tag[2:]:
            if current is not None:
                spans.append((current, start, i))
            current, start = tag[2:], i
    return spans
