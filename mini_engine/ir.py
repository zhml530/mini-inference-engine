"""Small SSA graph IR: single-result, pure, static-shape float32 operators."""
from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class TensorType:
    shape: tuple[int, ...]

    def __post_init__(self):
        if any(not isinstance(x, int) or x < 0 for x in self.shape):
            raise ValueError("Only concrete nonnegative dimensions are supported")

    @property
    def nbytes(self):
        from math import prod
        return prod(self.shape) * 4


@dataclass
class Node:
    op: str
    inputs: tuple[str, ...]
    output: str
    attrs: dict = field(default_factory=dict)


@dataclass
class Graph:
    inputs: dict[str, TensorType]
    constants: dict[str, np.ndarray]
    nodes: list[Node]
    outputs: tuple[str, ...]

    def dependencies(self):
        roots = set(self.inputs) | set(self.constants)
        if set(self.inputs) & set(self.constants):
            raise ValueError("Input/constant name collision")
        producers = {}
        for i, node in enumerate(self.nodes):
            if node.output in roots or node.output in producers:
                raise ValueError(f"Duplicate SSA definition: {node.output}")
            producers[node.output] = i
        deps = []
        for node in self.nodes:
            missing = set(node.inputs) - roots - producers.keys()
            if missing:
                raise ValueError(f"Undefined values: {missing}")
            deps.append({producers[x] for x in node.inputs if x in producers})
        if set(self.outputs) - roots - producers.keys():
            raise ValueError("Undefined graph output")
        if len(set(self.outputs)) != len(self.outputs) or not self.outputs:
            raise ValueError("Graph must have unique, nonempty outputs")
        return deps

    def ordered(self):
        deps = self.dependencies()
        users = [[] for _ in deps]
        pending = [len(d) for d in deps]
        for i, ds in enumerate(deps):
            for d in ds:
                users[d].append(i)
        ready = deque(i for i, n in enumerate(pending) if not n)
        order = []
        while ready:
            i = ready.popleft()
            order.append(self.nodes[i])
            for j in users[i]:
                pending[j] -= 1
                if pending[j] == 0:
                    ready.append(j)
        if len(order) != len(self.nodes):
            raise ValueError("Graph contains a cycle")
        return order

    def mermaid(self):
        names = {}
        lines = ["flowchart LR"]
        def ident(name):
            if name not in names:
                names[name] = "v" + str(len(names))
            return names[name]
        for name in list(self.inputs) + list(self.constants):
            label = name.replace('"', "'").replace("\n", " ")
            lines.append(f'    {ident(name)}["{label}"]')
        for i, node in enumerate(self.ordered()):
            nid = f"op{i}"
            lines.append(f'    {nid}["{node.op}"]')
            for inp in dict.fromkeys(node.inputs):
                lines.append(f"    {ident(inp)} --> {nid}")
            label = node.output.replace('"', "'").replace("\n", " ")
            lines.append(f'    {nid} --> {ident(node.output)}["{label}"]')
        return "\n".join(lines)


def infer_types(graph):
    """Propagate concrete shapes in topological order, without allocating tensors."""
    from .kernels import infer_shape
    types = dict(graph.inputs)
    for name, value in graph.constants.items():
        if not isinstance(value, np.ndarray) or value.dtype != np.float32:
            raise TypeError(f"{name}: expected float32 ndarray")
        types[name] = TensorType(value.shape)
    for n in graph.ordered():
        types[n.output] = TensorType(infer_shape(n.op, [types[x].shape for x in n.inputs], n.attrs))
    return types
