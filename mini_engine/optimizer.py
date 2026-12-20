"""Pure graph rewrites; all passes preserve externally visible output names."""
import json
from copy import deepcopy

import numpy as np

from .ir import Node, infer_types
from .kernels import KernelRegistry


def constant_folding(graph, max_bytes=1 << 20):
    types = infer_types(graph)
    registry = KernelRegistry()
    keep = []
    for n in graph.ordered():
        t = types[n.output]
        if all(x in graph.constants for x in n.inputs) and t.nbytes <= max_bytes:
            out = np.empty(t.shape, np.float32)
            registry.execute(n, [graph.constants[x] for x in n.inputs], out)
            graph.constants[n.output] = out
        else:
            keep.append(n)
    graph.nodes = keep


def cse(graph):
    seen, replace, keep = {}, {}, []
    for n in graph.ordered():
        n.inputs = tuple(replace.get(x, x) for x in n.inputs)
        key = (n.op, n.inputs, json.dumps(n.attrs, sort_keys=True))
        if key in seen and n.output not in graph.outputs:
            replace[n.output] = seen[key]
        else:
            seen.setdefault(key, n.output)
            keep.append(n)
    graph.nodes = keep


def dce(graph):
    needed = set(graph.outputs)
    keep = []
    for n in reversed(graph.ordered()):
        if n.output in needed:
            needed.update(n.inputs)
            keep.append(n)
    graph.nodes = list(reversed(keep))
    graph.constants = {k: v for k, v in graph.constants.items() if k in needed}


def fusion(graph):
    """Fuse single-use Add -> Relu. NumPy executes two ufuncs, not a fused native kernel."""
    count = {v: 1 for v in graph.outputs}
    for n in graph.nodes:
        for x in n.inputs:
            count[x] = count.get(x, 0) + 1
    producers = {n.output: n for n in graph.nodes}
    remove, rewritten = set(), []
    for n in graph.ordered():
        if n.op == "Relu":
            p = producers.get(n.inputs[0])
            if p and p.op == "Add" and count[p.output] == 1:
                remove.add(p.output)
                n = Node("AddRelu", p.inputs, n.output)
        rewritten.append(n)
    graph.nodes = [n for n in rewritten if n.output not in remove]


class PassManager:
    def __init__(self, passes=None):
        self.passes = passes if passes is not None else [constant_folding, cse, dce, fusion, dce]

    def run(self, graph):
        g = deepcopy(graph)
        report = []
        infer_types(g)
        for transform in self.passes:
            before = len(g.nodes)
            transform(g)
            infer_types(g)  # verifier after every pass
            report.append((transform.__name__, before, len(g.nodes)))
        return g, report
