"""Unified Natural-Language Pipeline connecting all Village AI pieces end-to-end.

Demonstrates REAL RAG augmentation (not just printing a snippet next to the trace):
- Encodes raw text prompts into the 12 trait doors using keyword cues.
- Fetches matching facts from Cave Wall memory and blends retrieved traits back in
  when a prompt is sparse/incomplete (proving RAG rescues accuracy on vague prompts!).
- Automatically detects apple/inventory checklist queries, parses color/origin/count
  filters, and calls the exact deterministic Counting Stick tool.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .checklist import ChecklistResult, run_checklist
from .memory import CaveWallMemory, generate_apple_inventory
from .model import InferenceTrace, TRAIT_NAMES, VillageLoopedMoE, archetype_vector

TRAIT_KEYWORDS: dict[str, list[tuple[str, float]]] = {
    "feathers": [("feather", 1.0), ("bird", 0.9), ("wings", 0.6), ("beak", 0.9), ("penguin", 1.0), ("eagle", 1.0), ("ostrich", 1.0), ("emu", 1.0), ("puffin", 1.0), ("sparrow", 1.0)],
    "swims": [("swim", 1.0), ("water", 0.8), ("river", 0.8), ("submerged", 0.9), ("flipper", 0.9), ("fish", 0.9), ("penguin", 0.95), ("salmon", 1.0), ("trout", 1.0), ("hippo", 0.8), ("walrus", 0.9)],
    "flies": [("fly", 0.95), ("flies", 0.95), ("soar", 1.0), ("sky", 0.8), ("eagle", 1.0), ("sparrow", 0.95)],
    "runs_on_land": [("land", 0.9), ("walk", 0.8), ("run", 0.9), ("legs", 0.8), ("ant", 0.9), ("beetle", 0.85), ("ostrich", 0.95), ("hippo", 0.8), ("insect", 0.7)],
    "fins": [("fin", 1.0), ("gill", 0.9), ("salmon", 1.0), ("trout", 0.95), ("upstream", 0.8)],
    "roots": [("root", 1.0), ("tree", 0.9), ("oak", 1.0), ("grass", 0.9), ("plant", 0.7), ("flytrap", 0.85)],
    "leaves": [("leaf", 1.0), ("leaves", 1.0), ("tree", 0.9), ("oak", 1.0), ("grass", 1.0), ("plant", 0.85), ("apple", 0.6), ("flytrap", 0.9)],
    "red": [("red", 1.0), ("crimson", 0.9)],
    "origin_afghan": [("afghan", 1.0), ("kabul", 0.9)],
    "tiny": [("tiny", 1.0), ("small", 0.8), ("ant", 1.0), ("beetle", 0.95), ("sparrow", 0.7), ("insect", 0.8)],
    "heavy": [("heavy", 1.0), ("giant", 0.9), ("big", 0.7), ("hippo", 1.0), ("walrus", 0.95), ("oak", 0.8), ("dense", 0.6)],
    "multi_step": [("find", 0.8), ("out of", 1.0), ("count", 0.9), ("why", 0.5), ("like a", 0.5), ("traps", 0.9), ("afghan", 0.8), ("semi-aquatic", 0.9), ("hippo", 0.9), ("flytrap", 0.95)],
}

COLORS = ["red", "green", "yellow", "pink"]
ORIGINS = ["afghan", "kashmiri", "shimla", "washington", "himachal", "fuji"]


@dataclass
class PipelineAnswer:
    prompt: str
    used_rag: bool
    cave_wall_hit: str
    rag_score: float
    trace: InferenceTrace
    checklist: ChecklistResult | None = None
    answer_text: str = ""
    details: dict[str, Any] = field(default_factory=dict)


def encode_prompt_traits(prompt: str) -> list[float]:
    """Encode free text into the 12-dim trait vector using simple cue matching."""
    low = prompt.lower()
    vec = [0.0] * len(TRAIT_NAMES)
    for idx, name in enumerate(TRAIT_NAMES):
        best = 0.0
        for kw, weight in TRAIT_KEYWORDS[name]:
            if kw in low:
                best = max(best, weight)
        vec[idx] = best
    # Handle explicit negation cues like "no flight" / "flightless" / "cannot fly"
    if any(neg in low for neg in ("flightless", "no flight", "cannot fly", "can't fly", "does not fly")):
        vec[TRAIT_NAMES.index("flies")] = 0.0
    return vec


def parse_apple_filters(prompt: str) -> tuple[list[tuple[str, Any]], int | None, int | None]:
    """Parse color, origin, pick_n, and optional inventory size from natural language."""
    low = prompt.lower()
    filters: list[tuple[str, Any]] = []
    for c in COLORS:
        if re.search(rf"\b{c}\b", low):
            filters.append(("color", c))
            break
    for o in ORIGINS:
        if re.search(rf"\b{o}\b", low):
            filters.append(("origin", o.capitalize()))
            break

    weight_ge = re.search(r"\b(?:over|above|min|at least)\s+(\d+)\s*g\b", low)
    if weight_ge:
        filters.append(("weight_g>=", int(weight_ge.group(1))))
    weight_le = re.search(r"\b(?:under|below|max|at most)\s+(\d+)\s*g\b", low)
    if weight_le:
        filters.append(("weight_g<=", int(weight_le.group(1))))

    pick_match = re.search(r"\b(?:find|want|get|pick)\s+(\d+)\b", low)
    pick_n = int(pick_match.group(1)) if pick_match else 1

    out_of_match = re.search(r"\bout\s+of\s+(\d[\d,]*)\b", low)
    inv_size = int(out_of_match.group(1).replace(",", "")) if out_of_match else None
    return filters, pick_n, inv_size


def _blend_traits(raw_vec: list[float], rag_vec: list[float], rag_weight: float = 0.55) -> list[float]:
    return [
        round(min(1.0, (1.0 - rag_weight) * r + rag_weight * g), 4)
        for r, g in zip(raw_vec, rag_vec)
    ]


class VillagePipeline:
    """End-to-end query runner joining Cave Wall RAG, Looped MoE, and Checklist Tool."""

    def __init__(self, model: VillageLoopedMoE, wall: CaveWallMemory) -> None:
        self.model = model
        self.wall = wall

    def ask(
        self,
        prompt: str,
        use_rag: bool = True,
        true_label: int | None = None,
        halt_threshold: float = 0.65,
    ) -> PipelineAnswer:
        low = prompt.lower()
        is_apple_query = "apple" in low and any(w in low for w in ("find", "want", "out of", "count", "pick"))

        raw_vec = encode_prompt_traits(prompt)
        checklist: ChecklistResult | None = None

        if is_apple_query:
            raw_vec[TRAIT_NAMES.index("leaves")] = max(raw_vec[TRAIT_NAMES.index("leaves")], 0.6)
            raw_vec[TRAIT_NAMES.index("multi_step")] = 1.0
            filters, pick_n, inv_size = parse_apple_filters(prompt)
            if inv_size and inv_size > 10:
                items = generate_apple_inventory(inv_size, seed=42)
            else:
                items = [r.metadata for r in self.wall.get_collection("apples")]
            checklist = run_checklist(items, filters, pick_n=pick_n)

        rag_hit_text = "none"
        rag_score = 0.0
        model_vec = raw_vec

        if use_rag:
            collection = "apples" if is_apple_query else "facts"
            hits = self.wall.search(prompt, top_k=1, collection=collection)
            if hits:
                rag_score, rec = hits[0]
                rag_hit_text = rec.text
                if collection == "facts" and "archetype" in rec.metadata:
                    # Only blend Cave Wall traits strongly when raw prompt signal is sparse!
                    raw_energy = sum(raw_vec)
                    w = 0.72 if raw_energy < 2.2 else 0.35
                    arch = archetype_vector(rec.metadata["archetype"])
                    model_vec = _blend_traits(raw_vec, arch.x, rag_weight=w)

        trace = self.model.infer(
            model_vec,
            query_name=prompt[:28],
            true_label=true_label,
            halt_threshold=halt_threshold,
            sparse_topk=True,
        )

        if checklist is not None:
            answer_text = f"Checklist result: {checklist.summary}"
        else:
            answer_text = f"{trace.predicted_class} (confidence {trace.confidence:.0%}, {trace.laps_used} lap(s))"

        return PipelineAnswer(
            prompt=prompt,
            used_rag=use_rag,
            cave_wall_hit=rag_hit_text,
            rag_score=round(rag_score, 3),
            trace=trace,
            checklist=checklist,
            answer_text=answer_text,
        )


def evaluate_rag_rescue(pipeline: VillagePipeline) -> dict[str, Any]:
    """Test vague/partial prompts where entity names are hidden to verify RAG genuinely rescues accuracy."""
    vague_probes: list[tuple[str, int]] = [
        ("dense bones flipper wings", 4),          # penguin without saying bird/swim
        ("hinged leaves traps insects", 7),        # venus flytrap without red/plant
        ("long legs rapid no flight", 5),          # ostrich without feathers
        ("submerged rivers mammal", 6),            # hippo without heavy/land
        ("upstream spawn river", 2),               # salmon without fish/fins
        ("produces acorns tree", 3),               # oak without roots/leaves
        ("lifts weight six-legged", 0),            # ant without tiny/land
        ("sharp vision broad wings", 1),           # eagle without bird/flies
    ]
    without_hits = 0
    with_hits = 0
    rows = []
    for text, label in vague_probes:
        no_rag = pipeline.ask(text, use_rag=False, true_label=label)
        yes_rag = pipeline.ask(text, use_rag=True, true_label=label)
        without_hits += int(bool(no_rag.trace.correct))
        with_hits += int(bool(yes_rag.trace.correct))
        rows.append(
            {
                "prompt": text,
                "without_rag": no_rag.trace.predicted_class,
                "without_rag_ok": bool(no_rag.trace.correct),
                "with_rag": yes_rag.trace.predicted_class,
                "with_rag_ok": bool(yes_rag.trace.correct),
                "cave_wall_hit": yes_rag.cave_wall_hit,
            }
        )
    n = len(vague_probes)
    return {
        "probe_count": n,
        "without_rag_accuracy": round(without_hits / n, 4),
        "with_rag_accuracy": round(with_hits / n, 4),
        "probes": rows,
    }
