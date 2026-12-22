"""Common subexpression elimination: merge nodes with the same op, inputs, and attrs."""
import json


def cse(graph):
    seen = {}
    for node in graph.ordered():
        # Topological order guarantees node.inputs were already canonicalized.
        key = (node.op, node.inputs, json.dumps(node.attrs, sort_keys=True))
        if key in seen and node.output not in graph.outputs:
            graph.replace_all_uses(node.output, seen[key])  # rewire its out-edges
            graph.remove_node(node)
        else:
            seen.setdefault(key, node.output)
