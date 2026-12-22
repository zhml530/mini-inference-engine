"""Run a pipeline of graph passes on a private copy, verifying the graph after each one.

All passes preserve the externally visible output names.
"""
from copy import deepcopy

from ..ir import infer_types
from .constant_folding import constant_folding
from .cse import cse
from .dce import dce
from .fold_batchnorm import fold_batchnorm
from .fusion import fusion

DEFAULT_PIPELINE = (constant_folding, fold_batchnorm, cse, dce, fusion, dce)


class PassManager:
    def __init__(self, passes=None):
        self.passes = list(DEFAULT_PIPELINE if passes is None else passes)

    def run(self, graph):
        """Return ``(optimized_graph, report)``; report rows are (pass, nodes before, after)."""
        g = deepcopy(graph)
        report = []
        infer_types(g)
        for transform in self.passes:
            before = len(g.nodes)
            transform(g)
            g.validate()      # SSA + edge invariants
            infer_types(g)    # acyclic + shapes still consistent
            report.append((transform.__name__, before, len(g.nodes)))
        return g, report
