"""Piece 5b: Checklist Funnel & Counting Stick (Structured Filter / Tool Use).

Instead of guessing counts in one blurry leap, the AI emits explicit filter rules
and delegates exact counting to a deterministic tool — guaranteeing zero miscounts
whether there are 10 apples or 10,000 apples.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ChecklistStep:
    rule: str
    input_count: int
    matched_count: int
    sample_ids: list[str] = field(default_factory=list)


@dataclass
class ChecklistResult:
    start_count: int
    steps: list[ChecklistStep]
    final_count: int
    picked: list[dict[str, Any]]
    summary: dict[str, Any]


def run_checklist(
    items: list[dict[str, Any]],
    filters: list[tuple[str, Any]],
    pick_n: int | None = None,
) -> ChecklistResult:
    """Apply ordered (field, value) filters step by step, recording exact counts."""
    current = list(items)
    start_count = len(current)
    steps: list[ChecklistStep] = []

    for key, expected in filters:
        in_count = len(current)
        op = "="
        field_name = key
        for cand_op in (">=", "<=", ">", "<"):
            if key.endswith(cand_op):
                op = cand_op
                field_name = key[: -len(cand_op)].strip()
                break

        if op == ">=":
            current = [row for row in current if float(row.get(field_name, float("-inf"))) >= float(expected)]
        elif op == "<=":
            current = [row for row in current if float(row.get(field_name, float("inf"))) <= float(expected)]
        elif op == ">":
            current = [row for row in current if float(row.get(field_name, float("-inf"))) > float(expected)]
        elif op == "<":
            current = [row for row in current if float(row.get(field_name, float("inf"))) < float(expected)]
        elif isinstance(expected, str):
            target = expected.lower()
            current = [row for row in current if str(row.get(field_name, "")).lower() == target]
        else:
            current = [row for row in current if row.get(field_name) == expected]
        rule_str = f"{field_name}{op}{expected}"
        steps.append(
            ChecklistStep(
                rule=rule_str,
                input_count=in_count,
                matched_count=len(current),
                sample_ids=[str(row.get("id", "")) for row in current[:5]],
            )
        )

    picked = current[:pick_n] if pick_n is not None else list(current)
    summary: dict[str, Any] = {"start": start_count}
    for idx, step in enumerate(steps):
        if idx == 0:
            summary[step.rule] = step.matched_count
        else:
            summary[f"{step.rule}_out_of_{step.input_count}"] = step.matched_count
    summary["final_picked"] = len(picked)

    return ChecklistResult(
        start_count=start_count,
        steps=steps,
        final_count=len(current),
        picked=picked,
        summary=summary,
    )
