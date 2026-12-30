"""Enterprise Inference Cost & ROI Modeler (transparent scenario math).

Computes modeled monthly/annual savings comparing:
1. Naive Always-Deep (every query hits the expensive model / static batch)
2. Continuous Batching Only (shared engine efficiency, no routing/cache/offload)
3. Village Adaptive Gateway (tool offload + exact/BM25 cache + complexity lane routing)

All figures are deterministic modeled estimates derived from the caller's own
inputs — never fabricated customer benchmarks.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class ROIScenario:
    requests_per_day: int = 100_000
    avg_input_tokens: int = 600
    avg_output_tokens: int = 250
    easy_share: float = 0.55
    medium_share: float = 0.30
    hard_share: float = 0.15
    fast_cost_per_1m_tokens_usd: float = 0.15
    deep_cost_per_1m_tokens_usd: float = 2.50
    cache_hit_rate: float = 0.18
    tool_offload_rate: float = 0.08
    batching_efficiency_factor: float = 0.58  # ~42% GPU-hour cut from continuous batching vs static
    gateway_license_monthly_usd: float = 499.0
    gpu_hourly_rate_usd: float = 3.38  # e.g., on-demand H100 class rate (Dec 2026)


@dataclass
class ROIReport:
    scenario: dict[str, Any]
    monthly_requests: int
    monthly_tokens_millions: float
    naive_monthly_usd: float
    batching_only_monthly_usd: float
    village_gateway_monthly_usd: float
    monthly_savings_vs_naive_usd: float
    annual_savings_vs_naive_usd: float
    savings_pct_vs_naive: float
    monthly_savings_vs_batching_usd: float
    savings_pct_vs_batching: float
    tool_offloaded_requests_monthly: int
    cached_requests_monthly: int
    fast_routed_requests_monthly: int
    deep_routed_requests_monthly: int
    net_monthly_after_license_usd: float
    roi_multiple_vs_license: float
    estimated_gpu_hours_saved_monthly: float
    assumptions_note: str


def _validate_scenario(s: ROIScenario) -> None:
    if s.requests_per_day <= 0:
        raise ValueError("requests_per_day must be > 0")
    total_share = s.easy_share + s.medium_share + s.hard_share
    if abs(total_share - 1.0) > 1e-3:
        raise ValueError(f"easy_share + medium_share + hard_share must sum to 1.0 (got {total_share:.4f})")
    for name in ("cache_hit_rate", "tool_offload_rate", "easy_share", "medium_share", "hard_share"):
        val = getattr(s, name)
        if not (0.0 <= val <= 1.0):
            raise ValueError(f"{name} must be in [0, 1] (got {val})")
    if s.cache_hit_rate + s.tool_offload_rate > 0.98:
        raise ValueError("cache_hit_rate + tool_offload_rate cannot exceed 0.98")
    if s.fast_cost_per_1m_tokens_usd < 0 or s.deep_cost_per_1m_tokens_usd < 0:
        raise ValueError("token prices must be non-negative")


def compute_roi(scenario: ROIScenario | None = None) -> ROIReport:
    """Calculate transparent modeled cost savings for any inference traffic profile."""
    s = scenario if scenario is not None else ROIScenario()
    _validate_scenario(s)

    monthly_reqs = s.requests_per_day * 30
    tokens_per_req = s.avg_input_tokens + s.avg_output_tokens
    monthly_tokens_m = (monthly_reqs * tokens_per_req) / 1_000_000.0

    # Baseline 1: every request hits the expensive/deep model with no caching/offload.
    naive_monthly = monthly_tokens_m * s.deep_cost_per_1m_tokens_usd

    # Baseline 2: continuous batching efficiency applied, still deep-only with no routing/cache.
    batching_monthly = naive_monthly * s.batching_efficiency_factor

    # Village Adaptive Gateway:
    # 1. Exact numeric/checklist tool offload -> ~0 LLM tokens (tiny local CPU cost omitted)
    # 2. Exact/BM25 response cache hit -> 0 LLM tokens
    # 3. Remaining traffic routed by complexity: easy -> fast, medium -> 50/50 fast/deep, hard -> deep
    tool_reqs = int(round(monthly_reqs * s.tool_offload_rate))
    cache_reqs = int(round(monthly_reqs * s.cache_hit_rate))
    llm_reqs = max(0, monthly_reqs - tool_reqs - cache_reqs)

    fast_frac = s.easy_share + 0.5 * s.medium_share
    deep_frac = s.hard_share + 0.5 * s.medium_share
    fast_reqs = int(round(llm_reqs * fast_frac))
    deep_reqs = max(0, llm_reqs - fast_reqs)

    fast_tokens_m = (fast_reqs * tokens_per_req) / 1_000_000.0
    deep_tokens_m = (deep_reqs * tokens_per_req) / 1_000_000.0
    gateway_monthly = (
        fast_tokens_m * s.fast_cost_per_1m_tokens_usd
        + deep_tokens_m * s.deep_cost_per_1m_tokens_usd
    )

    naive_monthly_r = round(naive_monthly, 2)
    batching_monthly_r = round(batching_monthly, 2)
    gateway_monthly_r = round(gateway_monthly, 2)

    savings_vs_naive = round(naive_monthly_r - gateway_monthly_r, 2)
    savings_vs_batch = round(batching_monthly_r - gateway_monthly_r, 2)
    pct_vs_naive = (savings_vs_naive / naive_monthly_r * 100.0) if naive_monthly_r > 0 else 0.0
    pct_vs_batch = (savings_vs_batch / batching_monthly_r * 100.0) if batching_monthly_r > 0 else 0.0
    net_after_license = round(savings_vs_naive - s.gateway_license_monthly_usd, 2)
    roi_mult = (
        round(savings_vs_naive / s.gateway_license_monthly_usd, 2)
        if s.gateway_license_monthly_usd > 0
        else 0.0
    )
    gpu_hrs_saved = (savings_vs_naive / s.gpu_hourly_rate_usd) if s.gpu_hourly_rate_usd > 0 else 0.0

    return ROIReport(
        scenario=asdict(s),
        monthly_requests=monthly_reqs,
        monthly_tokens_millions=round(monthly_tokens_m, 2),
        naive_monthly_usd=naive_monthly_r,
        batching_only_monthly_usd=batching_monthly_r,
        village_gateway_monthly_usd=gateway_monthly_r,
        monthly_savings_vs_naive_usd=savings_vs_naive,
        annual_savings_vs_naive_usd=round(savings_vs_naive * 12.0, 2),
        savings_pct_vs_naive=round(pct_vs_naive, 1),
        monthly_savings_vs_batching_usd=savings_vs_batch,
        savings_pct_vs_batching=round(pct_vs_batch, 1),
        tool_offloaded_requests_monthly=tool_reqs,
        cached_requests_monthly=cache_reqs,
        fast_routed_requests_monthly=fast_reqs,
        deep_routed_requests_monthly=deep_reqs,
        net_monthly_after_license_usd=net_after_license,
        roi_multiple_vs_license=roi_mult,
        estimated_gpu_hours_saved_monthly=round(gpu_hrs_saved, 1),
        assumptions_note=(
            "Modeled estimate from caller-supplied traffic/pricing inputs; assumes 50% of medium "
            "queries route to fast lane, 0 LLM tokens for cached or deterministic tool-offloaded requests, "
            "and excludes hosting/CPU overhead."
        ),
    )


def format_roi_markdown(report: ROIReport) -> str:
    return "\n".join([
        "### Modeled Monthly Inference ROI",
        "",
        f"- **Traffic:** {report.monthly_requests:,} req/month ({report.monthly_tokens_millions:,.2f}M tokens)",
        f"- **Naive (Always-Deep):** ${report.naive_monthly_usd:,.2f}/mo",
        f"- **Continuous Batching Only:** ${report.batching_only_monthly_usd:,.2f}/mo",
        f"- **Village Adaptive Gateway:** ${report.village_gateway_monthly_usd:,.2f}/mo",
        f"- **Savings vs Naive:** ${report.monthly_savings_vs_naive_usd:,.2f}/mo (**{report.savings_pct_vs_naive:.1f}%**, ${report.annual_savings_vs_naive_usd:,.2f}/yr)",
        f"- **Savings vs Batching Only:** ${report.monthly_savings_vs_batching_usd:,.2f}/mo (**{report.savings_pct_vs_batching:.1f}%**)",
        f"- **Traffic Breakdown:** {report.tool_offloaded_requests_monthly:,} tool-offloaded · {report.cached_requests_monthly:,} cached · {report.fast_routed_requests_monthly:,} fast · {report.deep_routed_requests_monthly:,} deep",
        f"- **Net After License:** ${report.net_monthly_after_license_usd:,.2f}/mo (**{report.roi_multiple_vs_license:.1f}x** ROI multiple)",
        f"- **Equivalent GPU-Hours Saved:** ~{report.estimated_gpu_hours_saved_monthly:,.1f} hrs/mo",
        "",
        f"_{report.assumptions_note}_",
    ])
