"""Village AI v0.7.0: Adaptive Inference Gateway, Learned Router, Replay & Looped-Compute Suite."""

from .adapters import build_sqlite_readonly_tools, build_webhook_tools_from_json
from .benchmark import REAL_WORLD_COMPARISON, run_multiseed_pointer_benchmark
from .checklist import ChecklistResult, ChecklistStep, run_checklist
from .gateway import (
    AdaptiveGateway,
    AuditRecord,
    BudgetExceededError,
    GatewayConfig,
    RateLimitExceededError,
    iter_sse_chunks,
    score_prompt_complexity,
)
from .memory import CaveWallMemory, build_default_cave_wall, generate_apple_inventory
from .model import InferenceTrace, VillageLoopedMoE, build_dataset
from .multihop import MULTIHOP_DIM_IN, build_multihop_dataset, encode_pointer_query, follow_hops
from .pipeline import PipelineAnswer, VillagePipeline, evaluate_rag_rescue
from .pointer import GraphQuery, LoopedPointerNet, build_sink_graph_dataset
from .redis_store import RedisSharedStore
from .replay import UNSEEN_MESSY_PROMPTS, format_replay_markdown, load_jsonl_prompts, run_replay_eval
from .roi import ROIReport, ROIScenario, compute_roi, format_roi_markdown
from .router import LearnedComplexityRouter, extract_features
from .scheduler import (
    DEFAULT_HARD_QUEUE_THRESHOLD,
    DEFAULT_SCALE_DOWN_COOLDOWN,
    DEFAULT_WAIT_PRESSURE_TICKS,
    Job,
    SchedulerMetrics,
    compare_schedulers,
    evaluate_schedulers_multiseed,
    run_pressure_autoscaling,
)
from .server import config_from_env, create_server
from .store import SQLiteStateStore
from .tools import (
    ToolHit,
    ToolRegistry,
    build_default_tool_registry,
    build_json_dataset_tool,
    safe_math_eval,
)
from .tuner import (
    LayoutTuneResult,
    SchedulerTuneResult,
    StopwatchReport,
    autotune_layout,
    autotune_scheduler_thresholds,
    compare_stopwatches,
)

__all__ = [
    "DEFAULT_HARD_QUEUE_THRESHOLD",
    "DEFAULT_SCALE_DOWN_COOLDOWN",
    "DEFAULT_WAIT_PRESSURE_TICKS",
    "MULTIHOP_DIM_IN",
    "REAL_WORLD_COMPARISON",
    "UNSEEN_MESSY_PROMPTS",
    "AdaptiveGateway",
    "AuditRecord",
    "BudgetExceededError",
    "CaveWallMemory",
    "ChecklistResult",
    "ChecklistStep",
    "GatewayConfig",
    "GraphQuery",
    "InferenceTrace",
    "Job",
    "LayoutTuneResult",
    "LearnedComplexityRouter",
    "LoopedPointerNet",
    "PipelineAnswer",
    "ROIReport",
    "ROIScenario",
    "RateLimitExceededError",
    "RedisSharedStore",
    "SQLiteStateStore",
    "SchedulerMetrics",
    "SchedulerTuneResult",
    "StopwatchReport",
    "ToolHit",
    "ToolRegistry",
    "VillageLoopedMoE",
    "VillagePipeline",
    "autotune_layout",
    "autotune_scheduler_thresholds",
    "build_dataset",
    "build_default_cave_wall",
    "build_default_tool_registry",
    "build_json_dataset_tool",
    "build_multihop_dataset",
    "build_sink_graph_dataset",
    "build_sqlite_readonly_tools",
    "build_webhook_tools_from_json",
    "compare_schedulers",
    "compare_stopwatches",
    "compute_roi",
    "config_from_env",
    "create_server",
    "encode_pointer_query",
    "evaluate_rag_rescue",
    "evaluate_schedulers_multiseed",
    "extract_features",
    "follow_hops",
    "format_replay_markdown",
    "format_roi_markdown",
    "generate_apple_inventory",
    "iter_sse_chunks",
    "load_jsonl_prompts",
    "run_checklist",
    "run_multiseed_pointer_benchmark",
    "run_pressure_autoscaling",
    "run_replay_eval",
    "safe_math_eval",
    "score_prompt_complexity",
]
