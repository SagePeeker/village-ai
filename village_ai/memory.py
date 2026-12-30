"""Piece 4: Cave Wall Lookup (External Memory / lightweight RAG).

Instead of cramming every factual record inside the small neural huts' weights,
facts live on an external "cave wall" and are fetched on demand by keywords or traits.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


@dataclass
class WallRecord:
    record_id: str
    collection: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


class CaveWallMemory:
    """In-memory TF-IDF + metadata lookup store simulating external RAG / Engram memory."""

    def __init__(self) -> None:
        self._records: list[WallRecord] = []
        self._doc_tokens: list[Counter[str]] = []
        self._df: Counter[str] = Counter()

    def add(
        self,
        record_id: str,
        collection: str,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        rec = WallRecord(
            record_id=record_id,
            collection=collection,
            text=text,
            metadata=dict(metadata or {}),
        )
        meta_text = " ".join(str(v) for v in rec.metadata.values() if isinstance(v, str))
        counts = Counter(_tokenize(f"{text} {meta_text}"))
        self._records.append(rec)
        self._doc_tokens.append(counts)
        for token in counts:
            self._df[token] += 1

    def get_collection(self, collection: str) -> list[WallRecord]:
        return [r for r in self._records if r.collection == collection]

    def search(
        self,
        query: str,
        top_k: int = 3,
        collection: str | None = None,
    ) -> list[tuple[float, WallRecord]]:
        q_tokens = _tokenize(query)
        if not q_tokens or not self._records:
            return []

        n_docs = len(self._records)
        scored: list[tuple[float, WallRecord]] = []
        for rec, counts in zip(self._records, self._doc_tokens):
            if collection is not None and rec.collection != collection:
                continue
            score = 0.0
            doc_len = sum(counts.values()) or 1
            for tok in q_tokens:
                tf = counts.get(tok, 0)
                if tf:
                    idf = math.log((n_docs + 1) / (self._df[tok] + 1)) + 1.0
                    score += (tf / doc_len) * idf
            if score > 0.0:
                scored.append((score, rec))

        scored.sort(key=lambda pair: (-pair[0], pair[1].record_id))
        return scored[:top_k]


def build_default_cave_wall() -> CaveWallMemory:
    """Populate the cave wall with creature facts (with trait hints) and the 10-apple pile."""
    wall = CaveWallMemory()
    facts = [
        ("fact_ant", "ant tiny six-legged land insect lifts weight soil", {"entity": "ant", "domain": "land", "archetype": "ant"}),
        ("fact_penguin", "penguin flightless bird feathers dense bones flipper wings swim fish water", {"entity": "penguin", "domain": "bird+fish", "archetype": "penguin"}),
        ("fact_ostrich", "ostrich large flightless bird feathers long legs runs rapidly land", {"entity": "ostrich", "domain": "bird+land", "archetype": "ostrich"}),
        ("fact_eagle", "eagle soaring bird feathers broad wings flies sharp vision sky", {"entity": "eagle", "domain": "bird", "archetype": "eagle"}),
        ("fact_salmon", "salmon anadromous fish fins swims river water upstream spawn", {"entity": "salmon", "domain": "fish", "archetype": "salmon"}),
        ("fact_hippo", "hippopotamus heavy semi-aquatic mammal walks land swims submerged rivers water", {"entity": "hippopotamus", "domain": "land+fish", "archetype": "hippopotamus"}),
        ("fact_flytrap", "venus flytrap carnivorous plant roots hinged leaves traps insects red", {"entity": "venus flytrap", "domain": "plant+land", "archetype": "venus_flytrap"}),
        ("fact_oak", "oak deep-rooted leafy plant tree roots leaves produces acorns heavy", {"entity": "oak", "domain": "plant", "archetype": "oak"}),
    ]
    for rid, text, meta in facts:
        wall.add(rid, "facts", text, meta)

    # Classic 10-apple pile: exactly 3 red, and out of those 3 exactly 1 is Afghan.
    for item in generate_classic_10_apples():
        wall.add(
            item["id"],
            "apples",
            f"{item['color']} {item['origin']} apple crispness {item['weight_g']}g",
            item,
        )
    return wall


def generate_classic_10_apples() -> list[dict[str, Any]]:
    """Deterministic 10-apple inventory: 3 red total, 1 red Afghan apple."""
    return [
        {"id": "A01", "color": "red", "origin": "Afghan", "weight_g": 182},
        {"id": "A02", "color": "red", "origin": "Kashmiri", "weight_g": 175},
        {"id": "A03", "color": "red", "origin": "Washington", "weight_g": 190},
        {"id": "A04", "color": "green", "origin": "Afghan", "weight_g": 168},
        {"id": "A05", "color": "green", "origin": "Shimla", "weight_g": 160},
        {"id": "A06", "color": "yellow", "origin": "Kashmiri", "weight_g": 170},
        {"id": "A07", "color": "green", "origin": "Washington", "weight_g": 185},
        {"id": "A08", "color": "yellow", "origin": "Afghan", "weight_g": 164},
        {"id": "A09", "color": "green", "origin": "Shimla", "weight_g": 158},
        {"id": "A10", "color": "yellow", "origin": "Washington", "weight_g": 179},
    ]


def generate_apple_inventory(count: int, seed: int = 42) -> list[dict[str, Any]]:
    """Generate a large inventory for stress-testing the exact checklist counting stick."""
    rng = random.Random(seed)
    colors = ["red", "green", "yellow", "pink"]
    origins = ["Afghan", "Kashmiri", "Shimla", "Washington", "Himachal", "Fuji"]
    items: list[dict[str, Any]] = []
    for i in range(count):
        items.append(
            {
                "id": f"A{i + 1:05d}",
                "color": rng.choice(colors),
                "origin": rng.choice(origins),
                "weight_g": rng.randint(140, 220),
            }
        )
    return items
