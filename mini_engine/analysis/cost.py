"""Illustrative roofline-style analytical cost model, not a measured prediction."""
from math import prod


def estimate_node(node, types, *, bandwidth_Bps=30e9, compute_flops=100e9,
                  overhead_us=1.0):
    """Simplified minimum traffic and FLOPs; ignores cache/workspace/parallelism."""
    if bandwidth_Bps <= 0 or compute_flops <= 0 or overhead_us < 0:
        raise ValueError("Invalid hardware assumptions")
    output = types[node.output]
    traffic = output.nbytes + sum(types[x].nbytes for x in node.inputs)
    if node.op == "MatMul":
        m, k = types[node.inputs[0]].shape
        _, n = types[node.inputs[1]].shape
        flops = 2*m*n*k
    elif node.op == "AddRelu":
        flops = 2*prod(output.shape)
    else:
        # Proxy for simple elementwise ops only. Reductions/nonlinear ops need calibration.
        flops = prod(output.shape)
    return {"bytes_proxy": traffic, "flops_proxy": flops,
            "estimated_us": overhead_us + max(traffic/bandwidth_Bps, flops/compute_flops)*1e6}
