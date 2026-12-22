"""Tensor type: the static shape of a float32 value flowing along a graph edge."""
from dataclasses import dataclass
from math import prod

FLOAT32_BYTES = 4


@dataclass(frozen=True)
class TensorType:
    shape: tuple[int, ...]

    def __post_init__(self):
        if any(not isinstance(x, int) or x < 0 for x in self.shape):
            raise ValueError("Only concrete nonnegative dimensions are supported")

    @property
    def nbytes(self):
        return prod(self.shape) * FLOAT32_BYTES
