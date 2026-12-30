"""Piece 4: Cave Wall Lookup (External Memory / lightweight RAG).

Instead of cramming every factual record inside the small neural huts' weights,
facts live on an external "cave wall" and are fetched on demand by keywords or traits.
"""

from __future__ import annotations

import difflib
import math
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "get", "how", "i", "in", "is", "it", "like", "me", "of",
    "on", "or", "out", "show", "that", "the", "this", "to", "what", "which",
    "why", "with", "would",
})


def _tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    tokens = TOKEN_RE.findall(text.lower())
    if not drop_stopwords:
        return tokens
    filtered = [t for t in tokens if t not in STOPWORDS]
    return filtered or tokens


@dataclass
class WallRecord:
    record_id: str
    collection: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


class CaveWallMemory:
    """In-memory Okapi BM25 + metadata + typo-tolerant store simulating external RAG / Engram memory."""

    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._records: list[WallRecord] = []
        self._doc_tokens: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._df: Counter[str] = Counter()
        self._id_to_idx: dict[str, int] = {}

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
        tokens = _tokenize(f"{text} {meta_text}")
        counts = Counter(tokens)

        if record_id in self._id_to_idx:
            idx = self._id_to_idx[record_id]
            for token in self._doc_tokens[idx]:
                self._df[token] -= 1
                if self._df[token] <= 0:
                    del self._df[token]
            self._records[idx] = rec
            self._doc_tokens[idx] = counts
            self._doc_lens[idx] = len(tokens)
        else:
            self._id_to_idx[record_id] = len(self._records)
            self._records.append(rec)
            self._doc_tokens.append(counts)
            self._doc_lens.append(len(tokens))

        for token in counts:
            self._df[token] += 1

    def get_collection(self, collection: str) -> list[WallRecord]:
        return [r for r in self._records if r.collection == collection]

    def _bm25_scores(
        self,
        q_tokens: list[str],
        collection: str | None = None,
    ) -> list[tuple[float, WallRecord]]:
        n_docs = len(self._records)
        avg_len = (sum(self._doc_lens) / n_docs) if n_docs else 1.0
        scored: list[tuple[float, WallRecord]] = []
        q_set = set(q_tokens)

        for rec, counts, dlen in zip(self._records, self._doc_tokens, self._doc_lens):
            if collection is not None and rec.collection != collection:
                continue
            score = 0.0
            for tok in q_tokens:
                tf = counts.get(tok, 0)
                if tf:
                    df = self._df[tok]
                    idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                    denom = tf + self.k1 * (1.0 - self.b + self.b * (dlen / max(avg_len, 1e-6)))
                    score += idf * ((tf * (self.k1 + 1.0)) / max(denom, 1e-6))
            entity = str(rec.metadata.get("entity", "")).lower()
            if entity and any(part in q_set for part in _tokenize(entity)):
                score += 0.65
            if score > 0.0:
                scored.append((score, rec))

        scored.sort(key=lambda pair: (-pair[0], pair[1].record_id))
        return scored

    def search(
        self,
        query: str,
        top_k: int = 3,
        collection: str | None = None,
        fuzzy_fallback: bool = True,
    ) -> list[tuple[float, WallRecord]]:
        q_tokens = _tokenize(query)
        if not q_tokens or not self._records:
            return []

        scored = self._bm25_scores(q_tokens, collection=collection)
        if not scored and fuzzy_fallback:
            vocab = list(self._df.keys())
            expanded: list[str] = []
            for tok in q_tokens:
                if len(tok) >= 4:
                    matches = difflib.get_close_matches(tok, vocab, n=1, cutoff=0.72)
                    expanded.extend(matches)
            if expanded:
                scored = [
                    (round(s * 0.85, 6), rec)
                    for s, rec in self._bm25_scores(expanded, collection=collection)
                ]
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
