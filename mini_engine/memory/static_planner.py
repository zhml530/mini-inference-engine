"""Ahead-of-time static memory planning: assign every value a fixed byte offset."""
from dataclasses import dataclass
from itertools import combinations

from .alignment import ALIGN, align
from .liveness import Interval


@dataclass
class MemoryPlan:
    intervals: list[Interval]
    offsets: dict[str, int]
    capacity: int

    def validate(self):
        """No two values that are alive at the same time may overlap in memory."""
        for x in self.intervals:
            o = self.offsets[x.name]
            assert o % ALIGN == 0 and o >= 0 and o + align(x.size) <= self.capacity
        for x, y in combinations(self.intervals, 2):
            if x.begin <= y.end and y.begin <= x.end:
                a, b = self.offsets[x.name], self.offsets[y.name]
                assert a + align(x.size) <= b or b + align(y.size) <= a, (x, y)


def plan_memory(intervals):
    """Linear scan with first-fit gaps among active ranges; deterministic, not optimal."""
    offsets, active, capacity = {}, [], 0
    for x in sorted(intervals, key=lambda v: (v.begin, v.name)):
        active = [a for a in active if a.end >= x.begin]
        pos = 0
        for a in sorted(active, key=lambda a: offsets[a.name]):
            start = offsets[a.name]
            if pos + align(x.size) <= start:
                break
            pos = max(pos, start + align(a.size))
        offsets[x.name] = pos
        capacity = max(capacity, pos + align(x.size))
        active.append(x)
    plan = MemoryPlan(intervals, offsets, capacity)
    plan.validate()
    return plan
