"""Village AI v0.6.0: Adaptive Inference Gateway, ROI Modeler & Looped-Compute Suite."""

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
from .roi import ROIReport, ROIScenario, compute_roi, format_roi_markdown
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
    "LoopedPointerNet",
    "PipelineAnswer",
    "ROIReport",
    "ROIScenario",
    "RateLimitExceededError",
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
    "compare_schedulers",
    "compare_stopwatches",
    "compute_roi",
    "config_from_env",
    "create_server",
    "encode_pointer_query",
    "evaluate_rag_rescue",
    "evaluate_schedulers_multiseed",
    "follow_hops",
    "format_roi_markdown",
    "generate_apple_inventory",
    "iter_sse_chunks",
    "run_checklist",
    "run_multiseed_pointer_benchmark",
    "run_pressure_autoscaling",
    "safe_math_eval",
    "score_prompt_complexity",
]
