"""Critical path: the most expensive chain of dependent nodes (follows in-edges)."""


def critical_path(graph, costs):
    """Longest node-weighted path; ``costs`` maps value name -> cost. Ignores resources.

    Returns ``(total_cost, [value names along the path])``.
    """
    best, parent = {}, {}
    for node in graph.ordered():
        prev = max(graph.predecessors(node), key=best.get, default=None)
        best[node] = costs.get(node.output, 0) + (best[prev] if prev is not None else 0)
        parent[node] = prev
    end = max(best, key=best.get, default=None)
    path = []
    node = end
    while node is not None:
        path.append(node.output)
        node = parent[node]
    return best.get(end, 0), path[::-1]
