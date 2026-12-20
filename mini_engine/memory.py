"""Actual NumPy-buffer suballocation; no hidden tensor allocation for planned outputs."""
from collections import Counter
from dataclasses import dataclass
from itertools import combinations

import numpy as np

ALIGN = 64


def align(n):
    return (max(1, n) + ALIGN - 1) // ALIGN * ALIGN


def aligned_region(n):
    raw = np.empty(n + ALIGN - 1, dtype=np.uint8)
    shift = (-raw.ctypes.data) % ALIGN
    return raw[shift:shift + n]


@dataclass(frozen=True)
class Interval:
    name: str
    begin: int
    end: int
    size: int


def liveness(graph, types):
    order = graph.ordered()
    last = {}
    for i, n in enumerate(order):
        for x in n.inputs:
            last[x] = i
    for x in graph.outputs:
        last[x] = len(order)  # keep until caller-owned result copied
    return [Interval(n.output, i, last.get(n.output, i), types[n.output].nbytes)
            for i, n in enumerate(order)]


def live_peak(intervals):
    # Closed intervals: operator reads inputs while writing outputs.
    return max((sum(x.size for x in intervals if x.begin <= i <= x.end)
                for i in range(max((x.end for x in intervals), default=0) + 1)), default=0)


@dataclass
class MemoryPlan:
    intervals: list[Interval]
    offsets: dict[str, int]
    capacity: int

    def validate(self):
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


@dataclass
class Block:
    region: int
    offset: int
    size: int
    available: bool = True


class Arena:
    """Best fit, split, coalesce; multiple backing regions, synchronous CPU only."""
    def __init__(self, initial=4096):
        self.initial = align(initial)
        self.regions = []
        self.blocks = []
        self.active = {}
        self.stats = Counter()

    @property
    def reserved(self):
        return sum(r.nbytes for r in self.regions)

    def allocate(self, key, tensor_type):
        if key in self.active:
            raise ValueError("Duplicate allocation")
        need = align(tensor_type.nbytes)
        candidates = [b for b in self.blocks if b.available and b.size >= need]
        if candidates:
            b = min(candidates, key=lambda b: b.size)
            self.stats["free_list_hits"] += 1
        else:
            size = max(self.initial, need, 2 * self.regions[-1].nbytes if self.regions else 0)
            b = Block(len(self.regions), 0, size)
            self.regions.append(aligned_region(size))
            self.blocks.append(b)
            self.stats["backing_allocations"] += 1
        if b.size > need:
            self.blocks.append(Block(b.region, b.offset + need, b.size - need))
            b.size = need
            self.stats["splits"] += 1
        b.available = False
        self.active[key] = b
        self.stats["allocation_requests"] += 1
        self.stats["peak_in_use"] = max(self.stats["peak_in_use"], sum(x.size for x in self.active.values()))
        return np.ndarray(tensor_type.shape, np.float32, buffer=self.regions[b.region], offset=b.offset)

    def free(self, key):
        b = self.active.pop(key)
        b.available = True
        merged = []
        for curr in sorted(self.blocks, key=lambda x: (x.region, x.offset)):
            if (merged and merged[-1].available and curr.available
                    and merged[-1].region == curr.region
                    and merged[-1].offset + merged[-1].size == curr.offset):
                merged[-1].size += curr.size
                self.stats["coalesces"] += 1
            else:
                merged.append(curr)
        self.blocks = merged

    def fragmentation(self):
        free = [b.size for b in self.blocks if b.available]
        return 1 - max(free) / sum(free) if free else 0.0

    def snapshot(self):
        return dict(self.stats, reserved_bytes=self.reserved,
                    in_use_bytes=sum(b.size for b in self.active.values()),
                    external_fragmentation=self.fragmentation())
