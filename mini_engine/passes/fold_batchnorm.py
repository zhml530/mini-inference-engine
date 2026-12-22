"""Fold inference-mode ``BatchNormalization`` into the ``Conv`` that feeds it.

BN computes ``y = x * a + c`` per output channel, with ``a = scale / sqrt(var + eps)``
and ``c = B - mean * a``. Since convolution is linear per output channel:

    BN(Conv(x, W, b)) = Conv(x, W * a[:, None, None, None], b * a + c)

Legal only when the Conv's single out-edge is the BN (nobody else needs the
un-normalized value) and all weights are constants.
"""
import numpy as np

from ..ir import Node


def _fresh(graph, hint):
    name, i = hint, 0
    while graph.is_defined(name):
        i += 1
        name = f"{hint}_{i}"
    return name


def fold_batchnorm(graph):
    for bn in graph.ordered():
        if bn.op != "BatchNormalization":
            continue
        conv = graph.in_edges(bn)[0].src
        if conv is None or conv.op != "Conv":
            continue
        if len(graph.out_edges(conv)) != 1 or conv.output in graph.outputs:
            continue
        params = list(bn.inputs[1:]) + list(conv.inputs[1:])
        if not all(p in graph.constants for p in params):
            continue
        scale, shift, mean, var = (graph.constants[v] for v in bn.inputs[1:])
        weight = graph.constants[conv.inputs[1]]
        bias = (graph.constants[conv.inputs[2]] if len(conv.inputs) == 3
                else np.zeros(weight.shape[0], np.float32))
        a = scale / np.sqrt(var + np.float32(bn.attrs.get("epsilon", 1e-5)))
        w_name, b_name = _fresh(graph, f"{bn.output}_w"), _fresh(graph, f"{bn.output}_b")
        graph.constants[w_name] = (weight * a.reshape(-1, 1, 1, 1)).astype(np.float32)
        graph.constants[b_name] = (bias * a + shift - mean * a).astype(np.float32)
        graph.replace_node(bn, Node("Conv", (conv.inputs[0], w_name, b_name), bn.output, dict(conv.attrs)))
        graph.remove_node(conv)  # its only consumer, the BN, is gone
