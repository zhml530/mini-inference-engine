"""Operator fusion: rewrite ``Relu(Add(a, b))`` into a single ``AddRelu(a, b)`` node.

Only legal when the Add has exactly one out-edge (the Relu) and is not a graph
output; otherwise another consumer would lose the un-rectified value. NumPy still
runs two ufuncs, so this is a graph-level rewrite rather than a native fused kernel.
"""
from ..ir import Node


def fusion(graph):
    for relu in graph.ordered():
        if relu.op != "Relu":
            continue
        add = graph.in_edges(relu)[0].src
        if add is None or add.op != "Add":
            continue
        if len(graph.out_edges(add)) != 1 or add.output in graph.outputs:
            continue
        graph.replace_node(relu, Node("AddRelu", add.inputs, relu.output))
        graph.remove_node(add)  # its only out-edge went away with the Relu
