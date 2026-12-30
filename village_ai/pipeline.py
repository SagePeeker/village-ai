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
    "feathers": [(r"\bfeather(?:s|ed)?\b", 1.0), (r"\bbird(?:s)?\b", 0.9), (r"\bwings?\b", 0.6), (r"\bbeak(?:s)?\b", 0.9), (r"\bpenguin(?:s)?\b", 1.0), (r"\beagle(?:s)?\b", 1.0), (r"\bostrich(?:es)?\b", 1.0), (r"\bemus?\b", 1.0), (r"\bpuffin(?:s)?\b", 1.0), (r"\bsparrow(?:s)?\b", 1.0)],
    "swims": [(r"\bswim(?:s|ming|mer)?\b", 1.0), (r"\bwater\b", 0.8), (r"\briver(?:s)?\b", 0.8), (r"\bsubmerged\b", 0.9), (r"\bflipper(?:s)?\b", 0.9), (r"\bfish(?:es)?\b", 0.9), (r"\bpenguin(?:s)?\b", 0.95), (r"\bsalmon\b", 1.0), (r"\btrout\b", 1.0), (r"\bhippo(?:potamus)?\b", 0.8), (r"\bwalrus(?:es)?\b", 0.9)],
    "flies": [(r"\bfl(?:y|ies|ying)\b", 0.95), (r"\bsoar(?:s|ing)?\b", 1.0), (r"\bsky\b", 0.8), (r"\beagle(?:s)?\b", 1.0), (r"\bsparrow(?:s)?\b", 0.95)],
    "runs_on_land": [(r"\bland\b", 0.9), (r"\bwalk(?:s|ing)?\b", 0.8), (r"\brun(?:s|ning)?\b", 0.9), (r"\blegs?\b", 0.8), (r"\bant(?:s)?\b", 0.9), (r"\bbeetle(?:s)?\b", 0.85), (r"\bostrich(?:es)?\b", 0.95), (r"\bhippo(?:potamus)?\b", 0.8), (r"\binsect(?:s)?\b", 0.7)],
    "fins": [(r"\bfin(?:s|ned)?\b", 1.0), (r"\bgill(?:s)?\b", 0.9), (r"\bsalmon\b", 1.0), (r"\btrout\b", 0.95), (r"\bupstream\b", 0.8)],
    "roots": [(r"\broot(?:s|ed)?\b", 1.0), (r"\btree(?:s)?\b", 0.9), (r"\boak(?:s)?\b", 1.0), (r"\bgrass\b", 0.9), (r"\bplant(?:s)?\b", 0.7), (r"\bflytrap(?:s)?\b", 0.85)],
    "leaves": [(r"\bleaf\b", 1.0), (r"\bleaves\b", 1.0), (r"\bleafy\b", 1.0), (r"\btree(?:s)?\b", 0.9), (r"\boak(?:s)?\b", 1.0), (r"\bgrass\b", 1.0), (r"\bplant(?:s)?\b", 0.85), (r"\bapple(?:s)?\b", 0.6), (r"\bflytrap(?:s)?\b", 0.9)],
    "red": [(r"\bred\b", 1.0), (r"\bcrimson\b", 0.9)],
    "origin_afghan": [(r"\bafghan(?:s)?\b", 1.0), (r"\bkabul\b", 0.9)],
    "tiny": [(r"\btiny\b", 1.0), (r"\bsmall\b", 0.8), (r"\bant(?:s)?\b", 1.0), (r"\bbeetle(?:s)?\b", 0.95), (r"\bsparrow(?:s)?\b", 0.7), (r"\binsect(?:s)?\b", 0.8)],
    "heavy": [(r"\bheavy\b", 1.0), (r"\bgiant\b", 0.9), (r"\bbig\b", 0.7), (r"\bhippo(?:potamus)?\b", 1.0), (r"\bwalrus(?:es)?\b", 0.95), (r"\boak(?:s)?\b", 0.8), (r"\bdense\b", 0.6)],
    "multi_step": [(r"\bfind\b", 0.8), (r"\bout\s+of\b", 1.0), (r"\bcount\b", 0.9), (r"\bwhy\b", 0.5), (r"\blike\s+a\b", 0.5), (r"\btraps?\b", 0.9), (r"\bafghan(?:s)?\b", 0.8), (r"\bsemi[- ]aquatic\b", 0.9), (r"\bhippo(?:potamus)?\b", 0.9), (r"\bflytrap(?:s)?\b", 0.95)],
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
    """Encode free text into the 12-dim trait vector using word-boundary cue matching."""
    low = prompt.lower()
    vec = [0.0] * len(TRAIT_NAMES)
    for idx, name in enumerate(TRAIT_NAMES):
        best = 0.0
        for pattern, weight in TRAIT_KEYWORDS[name]:
            if re.search(pattern, low):
                best = max(best, weight)
        vec[idx] = best
    # Handle explicit negation cues like "no flight" / "flightless" / "cannot fly"
    if any(neg in low for neg in ("flightless", "no flight", "cannot fly", "can't fly", "does not fly", "non-flying")):
        vec[TRAIT_NAMES.index("flies")] = 0.0
    return vec


def parse_apple_filters(prompt: str) -> tuple[list[tuple[str, Any]], int | None, int | None]:
    """Parse color, origin, weight bounds/ranges, pick_n (None for 'all'), and inventory size."""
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

    between = re.search(r"\bbetween\s+(\d+)\s*g?\s+and\s+(\d+)\s*g\b", low)
    if between:
        lo, hi = sorted((int(between.group(1)), int(between.group(2))))
        filters.append(("weight_g>=", lo))
        filters.append(("weight_g<=", hi))
    else:
        exact = re.search(r"\b(?:exactly|equals?)\s+(\d+)\s*g\b", low)
        if exact:
            filters.append(("weight_g", int(exact.group(1))))
        weight_ge = re.search(r"\b(?:over|above|min|at\s+least|more\s+than|heavier\s+than)\s+(\d+)\s*g\b", low)
        if weight_ge:
            filters.append(("weight_g>=", int(weight_ge.group(1))))
        weight_le = re.search(r"\b(?:under|below|max|at\s+most|less\s+than|lighter\s+than)\s+(\d+)\s*g\b", low)
        if weight_le:
            filters.append(("weight_g<=", int(weight_le.group(1))))

    if re.search(r"\b(?:find|want|get|pick|show|list)\s+all\b", low):
        pick_n: int | None = None
    else:
        pick_match = re.search(r"\b(?:find|want|get|pick|show|list)(?:\s+me)?\s+(\d+)\b", low)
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
        is_apple_query = bool(
            re.search(r"\bapples?\b", low)
            and re.search(r"\b(?:find|want|out\s+of|count|pick|show|list|filter)\b", low)
        )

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
