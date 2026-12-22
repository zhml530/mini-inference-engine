"""Constant folding: evaluate nodes whose inputs are all constants at compile time."""
import numpy as np

from ..ir import infer_types
from ..kernels import KernelRegistry


def constant_folding(graph, max_bytes=1 << 20):
    types = infer_types(graph)
    registry = KernelRegistry()
    for node in graph.ordered():
        in_edges = graph.in_edges(node)
        all_constant = all(e.src is None and e.value in graph.constants for e in in_edges)
        out_type = types[node.output]
        if not all_constant or out_type.nbytes > max_bytes:
            continue
        out = np.empty(out_type.shape, np.float32)
        registry.execute(node, [graph.constants[e.value] for e in in_edges], out)
        graph.constants[node.output] = out
        # Consumers keep reading the same value name, now served by a constant
        # instead of a node: their in-edges become source edges (src=None), which
        # lets the next nodes in topological order fold too.
        graph.remove_node(node)
