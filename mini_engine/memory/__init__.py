"""Stage 3 — Memory: liveness analysis, static offset planning, and a dynamic arena."""
from .alignment import ALIGN, align, aligned_region
from .arena import Arena, Block
from .liveness import Interval, live_peak, liveness
from .static_planner import MemoryPlan, plan_memory

__all__ = ["ALIGN", "Arena", "Block", "Interval", "MemoryPlan", "align", "aligned_region",
           "live_peak", "liveness", "plan_memory"]
