"""Village AI v4: Zero-oracle pure-Python prototype of a 7-piece looped AI stack."""

from .checklist import ChecklistResult, ChecklistStep, run_checklist
from .memory import CaveWallMemory, build_default_cave_wall, generate_apple_inventory
from .model import InferenceTrace, VillageLoopedMoE, build_dataset
from .multihop import MULTIHOP_DIM_IN, build_multihop_dataset, encode_pointer_query, follow_hops
from .pipeline import PipelineAnswer, VillagePipeline, evaluate_rag_rescue
from .pointer import GraphQuery, LoopedPointerNet, build_sink_graph_dataset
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
    "CaveWallMemory",
    "ChecklistResult",
    "ChecklistStep",
    "GraphQuery",
    "InferenceTrace",
    "Job",
    "LayoutTuneResult",
    "LoopedPointerNet",
    "PipelineAnswer",
    "SchedulerMetrics",
    "SchedulerTuneResult",
    "StopwatchReport",
    "VillageLoopedMoE",
    "VillagePipeline",
    "autotune_layout",
    "autotune_scheduler_thresholds",
    "build_default_cave_wall",
    "build_dataset",
    "build_multihop_dataset",
    "build_sink_graph_dataset",
    "compare_schedulers",
    "compare_stopwatches",
    "encode_pointer_query",
    "evaluate_rag_rescue",
    "evaluate_schedulers_multiseed",
    "follow_hops",
    "generate_apple_inventory",
    "run_checklist",
    "run_pressure_autoscaling",
]
