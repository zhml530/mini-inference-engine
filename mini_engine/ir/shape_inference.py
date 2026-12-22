"""Shape inference: per-operator shape rules plus a whole-graph propagation driver.

Shapes are computed without allocating tensors. Each rule receives the input
shapes and the node attributes and returns the output shape. Every operator
needs a rule here *and* a kernel in ``mini_engine.kernels``.

Attributes are already in *canonical engine form*: the ONNX importer resolves
optional inputs, defaults, negative axes, and opset differences before building
engine nodes, so the rules below stay short.
"""
from math import ceil, prod

import numpy as np

from .tensor import TensorType

SHAPE_RULES = {}


def shape_rule(*ops):
    def register(fn):
        for op in ops:
            SHAPE_RULES[op] = fn
        return fn
    return register


def infer_shape(op, shapes, attrs):
    """Output shape of one operator, given its input shapes and attributes."""
    try:
        rule = SHAPE_RULES[op]
    except KeyError:
        raise NotImplementedError(op) from None
    return tuple(int(d) for d in rule([tuple(s) for s in shapes], attrs))


def infer_types(graph):
    """Propagate concrete shapes in topological order; returns {value name: TensorType}."""
    types = dict(graph.inputs)
    for name, value in graph.constants.items():
        if not isinstance(value, np.ndarray) or value.dtype != np.float32:
            raise TypeError(f"{name}: expected float32 ndarray")
        types[name] = TensorType(value.shape)
    for node in graph.ordered():
        shapes = [types[edge.value].shape for edge in graph.in_edges(node)]
        types[node.output] = TensorType(infer_shape(node.op, shapes, node.attrs))
    return types


def _expect_inputs(shapes, *counts):
    if len(shapes) not in counts:
        raise ValueError(f"expected {' or '.join(map(str, counts))} inputs, got {len(shapes)}")


def _axis(axis, rank):
    if not -rank <= axis < max(rank, 1):
        raise ValueError(f"Invalid axis {axis} for rank {rank}")
    return axis % rank if rank else 0


# ------------------------------------------------------------- elementwise
@shape_rule("Relu", "Clip", "Sigmoid", "Identity")
def _unary(shapes, attrs):
    _expect_inputs(shapes, 1)
    return shapes[0]


@shape_rule("Add", "Sub", "Mul", "Div", "AddRelu")
def _binary(shapes, attrs):
    _expect_inputs(shapes, 2)
    return np.broadcast_shapes(*shapes)


# ---------------------------------------------- linear algebra and reductions
@shape_rule("MatMul")
def _matmul(shapes, attrs):
    """NumPy matmul semantics: batched, broadcast leading dims, 1-D operands allowed."""
    _expect_inputs(shapes, 2)
    a, b = shapes
    if not a or not b:
        raise ValueError("MatMul operands must have rank >= 1")
    a2 = (1, *a) if len(a) == 1 else a
    b2 = (*b, 1) if len(b) == 1 else b
    if a2[-1] != b2[-2]:
        raise ValueError(f"MatMul inner dimensions differ: {a} x {b}")
    out = (*np.broadcast_shapes(a2[:-2], b2[:-2]), a2[-2], b2[-1])
    if len(a) == 1:
        out = out[:-2] + out[-1:]
    if len(b) == 1:
        out = out[:-1]
    return out


@shape_rule("Gemm")
def _gemm(shapes, attrs):
    _expect_inputs(shapes, 2, 3)
    a, b = shapes[:2]
    if len(a) != 2 or len(b) != 2:
        raise ValueError("Gemm operands must be rank 2")
    m, k = a[::-1] if attrs.get("transA") else a
    k2, n = b[::-1] if attrs.get("transB") else b
    if k != k2:
        raise ValueError("Gemm inner dimensions differ")
    if len(shapes) == 3 and np.broadcast_shapes(shapes[2], (m, n)) != (m, n):
        raise ValueError("Gemm C must broadcast to (M, N)")
    return (m, n)


@shape_rule("Softmax")
def _softmax(shapes, attrs):
    _expect_inputs(shapes, 1)
    x = shapes[0]
    if x[_axis(attrs.get("axis", -1), len(x))] == 0:
        raise ValueError("Empty softmax axis")
    return x


@shape_rule("ReduceMean")
def _reduce_mean(shapes, attrs):
    _expect_inputs(shapes, 1)
    x = shapes[0]
    axes = attrs.get("axes")
    axes = set(range(len(x))) if axes is None else {_axis(a, len(x)) for a in axes}
    if any(x[a] == 0 for a in axes):
        raise ValueError("Empty reduction axis")
    keep = attrs.get("keepdims", True)
    return tuple(1 if i in axes else d for i, d in enumerate(x) if keep or i not in axes)


# ------------------------------------------------------------------ NCHW ops
def spatial_parameters(shape, kernel, attrs):
    """Resolve strides/pads/dilations/auto_pad/ceil_mode for 2-D NCHW windows.

    Returns ``(strides, pads, dilations, output_hw)`` with pads ordered
    ``(top, left, bottom, right)`` as in ONNX.
    """
    if len(shape) != 4 or len(kernel) != 2 or any(k <= 0 for k in kernel):
        raise ValueError("Expected NCHW input and a positive 2-D kernel")
    strides = tuple(attrs.get("strides", (1, 1)))
    dilations = tuple(attrs.get("dilations", (1, 1)))
    pads = tuple(attrs.get("pads", (0, 0, 0, 0)))
    if len(strides) != 2 or any(s <= 0 for s in strides):
        raise ValueError("Expected two positive strides")
    if len(dilations) != 2 or any(d <= 0 for d in dilations):
        raise ValueError("Expected two positive dilations")
    if len(pads) != 4 or any(p < 0 for p in pads):
        raise ValueError("Expected four nonnegative pads")
    effective = [(k - 1) * d + 1 for k, d in zip(kernel, dilations)]
    auto_pad = attrs.get("auto_pad", "NOTSET")
    if auto_pad in {"SAME_UPPER", "SAME_LOWER"}:
        total = [max(0, ((size + stride - 1) // stride - 1) * stride + k - size)
                 for size, stride, k in zip(shape[2:], strides, effective)]
        before = [p // 2 if auto_pad == "SAME_UPPER" else (p + 1) // 2 for p in total]
        pads = (*before, *(p - b for p, b in zip(total, before)))
    elif auto_pad == "VALID":
        pads = (0, 0, 0, 0)
    elif auto_pad != "NOTSET":
        raise ValueError("Unsupported auto_pad")
    output = []
    for i, (size, k, stride) in enumerate(zip(shape[2:], effective, strides)):
        span = size + pads[i] + pads[i + 2] - k
        if span < 0:
            raise ValueError("Kernel is larger than the padded input")
        n = (ceil(span / stride) if attrs.get("ceil_mode") else span // stride) + 1
        if attrs.get("ceil_mode") and (n - 1) * stride >= size + pads[i]:
            n -= 1  # the last window must start inside the input or the leading pad
        output.append(n)
    return strides, pads, dilations, tuple(output)


@shape_rule("Conv")
def _conv(shapes, attrs):
    _expect_inputs(shapes, 2, 3)
    x, w = shapes[:2]
    if len(w) != 4:
        raise ValueError("Conv requires NCHW input and OIHW weights (2-D only)")
    group = attrs.get("group", 1)
    if group < 1 or x[1] % group or w[0] % group or x[1] // group != w[1]:
        raise ValueError("Conv channel/group mismatch")
    kernel = tuple(attrs.get("kernel_shape", w[2:]))
    if kernel != w[2:]:
        raise ValueError("Conv kernel_shape does not match the weights")
    if len(shapes) == 3 and shapes[2] != (w[0],):
        raise ValueError("Conv bias must have one value per output channel")
    *_, spatial = spatial_parameters(x, kernel, attrs)
    return (x[0], w[0], *spatial)


@shape_rule("MaxPool", "AveragePool")
def _pool(shapes, attrs):
    _expect_inputs(shapes, 1)
    *_, spatial = spatial_parameters(shapes[0], tuple(attrs["kernel_shape"]), attrs)
    return (*shapes[0][:2], *spatial)


@shape_rule("GlobalAveragePool")
def _global_pool(shapes, attrs):
    _expect_inputs(shapes, 1)
    if len(shapes[0]) != 4:
        raise ValueError("GlobalAveragePool expects NCHW input")
    return (*shapes[0][:2], 1, 1)


@shape_rule("BatchNormalization")
def _batch_norm(shapes, attrs):
    _expect_inputs(shapes, 5)
    x, *params = shapes
    if len(x) != 4 or any(p != (x[1],) for p in params):
        raise ValueError("BatchNormalization expects NCHW input and per-channel parameters")
    return x


@shape_rule("Resize")
def _resize(shapes, attrs):
    _expect_inputs(shapes, 1)
    if len(shapes[0]) != 4:
        raise ValueError("Resize supports NCHW input only")
    return (*shapes[0][:2], *attrs["sizes"])


# --------------------------------------------------------- layout / indexing
@shape_rule("Reshape")
def _reshape(shapes, attrs):
    _expect_inputs(shapes, 1)
    s = shapes[0]
    target = list(attrs["shape"])
    if target.count(-1) > 1 or any(x < -1 for x in target):
        raise ValueError("Invalid reshape")
    if -1 in target:
        known = prod(x for x in target if x != -1)
        if not known or prod(s) % known:
            raise ValueError("Cannot infer reshape dimension")
        target[target.index(-1)] = prod(s) // known
    if prod(target) != prod(s):
        raise ValueError("Reshape size mismatch")
    return tuple(target)


@shape_rule("Transpose")
def _transpose(shapes, attrs):
    _expect_inputs(shapes, 1)
    s = shapes[0]
    axes = tuple(attrs.get("perm", reversed(range(len(s)))))
    if sorted(axes) != list(range(len(s))):
        raise ValueError("Invalid transpose permutation")
    return tuple(s[i] for i in axes)


@shape_rule("Concat")
def _concat(shapes, attrs):
    if not shapes:
        raise ValueError("Concat needs inputs")
    s = shapes[0]
    axis = _axis(attrs.get("axis", -1), len(s))
    if any(len(t) != len(s) or any(t[i] != s[i] for i in range(len(s)) if i != axis)
           for t in shapes):
        raise ValueError("Concat shape mismatch")
    return tuple(sum(t[i] for t in shapes) if i == axis else s[i] for i in range(len(s)))


@shape_rule("Slice")
def _slice(shapes, attrs):
    _expect_inputs(shapes, 1)
    out = list(shapes[0])
    for start, end, axis, step in zip(attrs["starts"], attrs["ends"], attrs["axes"], attrs["steps"]):
        out[axis] = len(range(*slice(start, end, step).indices(out[axis])))
    return tuple(out)
