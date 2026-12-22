"""Dynamic arena: real NumPy-buffer suballocation with best fit, split, and coalesce."""
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .alignment import align, aligned_region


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
