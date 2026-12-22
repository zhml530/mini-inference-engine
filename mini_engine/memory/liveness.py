"""Live-interval analysis over a serial execution order."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Interval:
    name: str   # value name
    begin: int  # step that writes the value
    end: int    # last step that reads it (inclusive)
    size: int   # bytes


def liveness(graph, types):
    """One interval per node output; a value dies at its last consumer (last out-edge)."""
    order = graph.ordered()
    step = {node: i for i, node in enumerate(order)}
    intervals = []
    for i, node in enumerate(order):
        end = max((step[e.dst] for e in graph.out_edges(node)), default=i)
        if node.output in graph.outputs:
            end = len(order)  # keep until the caller-owned result is copied out
        intervals.append(Interval(node.output, i, end, types[node.output].nbytes))
    return intervals


def live_peak(intervals):
    """Largest sum of sizes alive at one step. Closed intervals: an operator reads its
    inputs while writing its output, so both are alive during that step."""
    last_step = max((x.end for x in intervals), default=0)
    return max((sum(x.size for x in intervals if x.begin <= i <= x.end)
                for i in range(last_step + 1)), default=0)
