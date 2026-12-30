"""Real-Traffic Replay & Honest Router Evaluation Harness (`village_ai/replay.py`).

Lets buyers or engineers evaluate cost AND accuracy side by side on either:
1. Their own real traffic log (`traffic.jsonl`, one JSON object per line with
   `{"prompt": "...", "needs_deep": true/false}`)
2. A built-in realistic messy-human prompt suite (strictly DISJOINT from the
   starter calibration examples in `router.py`!) covering:
   - tricky everyday-word logic & troubleshooting (no obvious keywords like "prove"/"debug"!)
   - easy greetings / FAQs / repeat queries
   - exact math & business dataset lookups

Compares 4 policies honestly:
- Always-Deep baseline
- Old v0.6 Keyword Router
- New v0.7 Learned Router
- Full v0.7 Gateway (Learned Router + Exact Cache + `$0` Safe Tools)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .gateway import _estimate_tokens, score_prompt_complexity as legacy_keyword_score
from .router import LearnedComplexityRouter
from .tools import ToolRegistry, build_default_tool_registry

# Strictly DISJOINT from `_STARTER_EXAMPLES` in router.py!
UNSEEN_MESSY_PROMPTS: list[tuple[str, bool]] = [
    # Easy everyday prompts (needs_deep=False)
    ("hey good morning", False),
    ("thanks!", False),
    ("what is the capital of brazil", False),
    ("translate thank you to japanese", False),
    ("how many minutes in two hours", False),
    ("what does pdf stand for", False),
    ("name five fruits", False),
    ("how do you spell accommodation", False),
    ("where can I update my email", False),
    ("give me a quick birthday wish", False),
    ("what continent is egypt in", False),
    ("who invented the telephone", False),
    # Long easy prompts (guards against cheating via word length!)
    ("could you please remind me what the capital city of france is right now", False),
    ("hi there, can you tell me how to say good night in italian please", False),
    ("thank you so much for helping, where do I change my phone number on settings", False),
    ("hello friend, please write a very short happy birthday wish for my cousin sam", False),
    # Repeat FAQ prompts (cache hits!)
    ("what is the capital of brazil", False),
    ("where can I update my email", False),
    ("thanks!", False),
    # Deterministic `$0` tool offload prompts (exact math!)
    ("calculate 18% of 4250", False),
    ("what is (1200 * 1.18) / 4?", False),
    ("calculate 15% of 2800", False),
    # Short tricky prompts (no technical keywords AND short length!)
    ("two fathers two sons split three eggs how", True),
    ("is zero even or odd and why", True),
    ("if all a are b are all b a", True),
    ("why does wet dark cloth look darker", True),
    # Tricky everyday-word hard prompts (NO "prove"/"debug"/"architect"/"deadlock" keywords!)
    ("my checkout works when one person buys yet loses the discount when two friends click at once", True),
    ("every box in the warehouse is mislabeled and I may peek at just one item to fix them all", True),
    ("we doubled the support staff last month yet customers wait twice as long for a reply why", True),
    ("if anna sits beside ben but never across from cara who sits next to dave at a round table", True),
    ("my phone charges fine overnight yet dies at forty percent whenever I step outside in the cold", True),
    ("we pay the exact same cloud bill every week except every third friday it jumps suddenly why", True),
    ("first apply the loyalty credit then add shipping unless the customer already has free delivery", True),
    ("a bat and a ball cost eleven dollars together and the bat costs ten more than the ball", True),
    ("my spreadsheet totals match the receipt for small orders then drift off once rows are duplicated", True),
    ("should I pay off the smaller high rate loan before the bigger low rate loan if cash is tight", True),
    ("our backup job finishes fine on sunday yet wipes out monday morning reports when it runs late", True),
    ("two cousins share the same birthday in different time zones how can one celebrate twice", True),
    ("check our return rule for a way a buyer could keep the free gift and still get full money back", True),
    ("we stopped touching the website last week yet images suddenly load sideways only on older phones", True),
]


def load_jsonl_prompts(path: str) -> list[tuple[str, bool]]:
    rows: list[tuple[str, bool]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        prompt = str(obj["prompt"])
        if "needs_deep" in obj:
            needs_deep = bool(obj["needs_deep"])
        elif "fast_ok" in obj:
            needs_deep = not bool(obj["fast_ok"])
        else:
            raise ValueError("JSONL rows must include 'needs_deep' or 'fast_ok'")
        rows.append((prompt, needs_deep))
    return rows


def run_replay_eval(
    dataset: list[tuple[str, bool]] | None = None,
    fast_cost_per_1m: float = 0.15,
    deep_cost_per_1m: float = 2.50,
    keyword_threshold: float = 0.55,
    learned_threshold: float = 0.50,
    avg_completion_tokens: int = 180,
    tools: ToolRegistry | None = None,
    router: LearnedComplexityRouter | None = None,
) -> dict[str, Any]:
    """Compare Always-Deep, Legacy Keyword Router, Learned Router, and Full v0.7 Gateway."""
    rows = dataset if dataset is not None else UNSEEN_MESSY_PROMPTS
    reg = tools if tools is not None else build_default_tool_registry()
    l_router = router if router is not None else LearnedComplexityRouter()

    n = len(rows)
    if n == 0:
        raise ValueError("Replay dataset is empty")

    # Separate tracking for hard-prompt recall (missed hard prompts hurt quality!).
    total_hard = sum(1 for _, nd in rows if nd)
    total_easy = n - total_hard

    def eval_policy(mode: str) -> dict[str, Any]:
        cost = 0.0
        missed_hard = 0
        over_routed_easy = 0
        cache_hits = 0
        tool_hits = 0
        fast_cnt = 0
        deep_cnt = 0
        seen_cache: set[str] = set()

        for prompt, needs_deep in rows:
            tok = _estimate_tokens(prompt) + avg_completion_tokens
            norm = prompt.strip().lower()
            if mode == "full_v07_gateway":
                if norm in seen_cache:
                    cache_hits += 1
                    continue
                if reg.match(prompt) is not None:
                    tool_hits += 1
                    seen_cache.add(norm)
                    continue
                go_deep = l_router.score(prompt) >= learned_threshold
                seen_cache.add(norm)
            elif mode == "learned_router_only":
                go_deep = l_router.score(prompt) >= learned_threshold
            elif mode == "legacy_keyword_router":
                go_deep = legacy_keyword_score(prompt) >= keyword_threshold
            else:
                go_deep = True

            if go_deep:
                deep_cnt += 1
                cost += (tok / 1_000_000.0) * deep_cost_per_1m
                if not needs_deep:
                    over_routed_easy += 1
            else:
                fast_cnt += 1
                cost += (tok / 1_000_000.0) * fast_cost_per_1m
                if needs_deep:
                    missed_hard += 1

        hard_recall = ((total_hard - missed_hard) / total_hard) if total_hard else 1.0
        easy_fast_rate = ((total_easy - over_routed_easy) / total_easy) if total_easy else 1.0
        return {
            "policy": mode,
            "hard_caught": f"{total_hard - missed_hard}/{total_hard}",
            "hard_recall": round(hard_recall, 4),
            "missed_hard_prompts": missed_hard,
            "easy_kept_cheap_rate": round(easy_fast_rate, 4),
            "cache_hits": cache_hits,
            "tool_hits": tool_hits,
            "fast_calls": fast_cnt,
            "deep_calls": deep_cnt,
            "cost_usd_per_run": round(cost, 6),
        }

    always = eval_policy("always_deep")
    legacy = eval_policy("legacy_keyword_router")
    learned = eval_policy("learned_router_only")
    full = eval_policy("full_v07_gateway")

    base_cost = always["cost_usd_per_run"] or 1e-9
    for pol in (always, legacy, learned, full):
        pol["cost_savings_pct_vs_deep"] = round((1.0 - pol["cost_usd_per_run"] / base_cost) * 100.0, 1)

    return {
        "prompt_count": n,
        "hard_prompt_count": total_hard,
        "easy_prompt_count": total_easy,
        "policies": [always, legacy, learned, full],
    }


def format_replay_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"### Unseen Messy-Human Prompt Replay ({report['prompt_count']} prompts: {report['hard_prompt_count']} tricky, {report['easy_prompt_count']} easy/repeat/math)",
        "",
        "| Policy | Tricky Caught | Missed Tricky | Cache Hits | Tool Hits | Cost Saved vs Always-Deep |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for p in report["policies"]:
        lines.append(
            f"| `{p['policy']}` | {p['hard_caught']} ({p['hard_recall']:.0%}) | "
            f"{p['missed_hard_prompts']} | {p['cache_hits']} | {p['tool_hits']} | "
            f"**{p['cost_savings_pct_vs_deep']:.1f}%** |"
        )
    return "\n".join(lines)
