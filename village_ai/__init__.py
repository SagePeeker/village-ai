"""Village AI v3: Zero-oracle pure-Python prototype of a 7-piece looped AI stack."""

from .checklist import ChecklistResult, ChecklistStep, run_checklist
from .memory import CaveWallMemory, build_default_cave_wall, generate_apple_inventory
from .model import InferenceTrace, VillageLoopedMoE, build_dataset
from .multihop import MULTIHOP_DIM_IN, build_multihop_dataset, encode_pointer_query, follow_hops
from .pipeline import PipelineAnswer, VillagePipeline, evaluate_rag_rescue
from .scheduler import Job, SchedulerMetrics, compare_schedulers
from .tuner import (
    LayoutTuneResult,
    SchedulerTuneResult,
    StopwatchReport,
    autotune_layout,
    autotune_scheduler_thresholds,
    compare_stopwatches,
)

__all__ = [
    "MULTIHOP_DIM_IN",
    "CaveWallMemory",
    "ChecklistResult",
    "ChecklistStep",
    "InferenceTrace",
    "Job",
    "LayoutTuneResult",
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
    "compare_schedulers",
    "compare_stopwatches",
    "encode_pointer_query",
    "evaluate_rag_rescue",
    "follow_hops",
    "generate_apple_inventory",
    "run_checklist",
]
