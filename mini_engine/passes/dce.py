"""Dead code elimination: keep only nodes reachable backwards from the graph outputs."""


def dce(graph):
    live = set()
    worklist = [graph.producer(x) for x in graph.outputs]
    while worklist:
        node = worklist.pop()
        if node is None or node in live:
            continue
        live.add(node)
        worklist.extend(graph.predecessors(node))  # walk in-edges backwards
    # Reverse topological order: a dead node's consumers are removed before it.
    for node in reversed(graph.ordered()):
        if node not in live:
            graph.remove_node(node)
    used = {e.value for node in graph.nodes for e in graph.in_edges(node)} | set(graph.outputs)
    graph.constants = {k: v for k, v in graph.constants.items() if k in used}
