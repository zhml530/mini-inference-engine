"""Kernel registry + shape contracts. Outputs are allocated by the runtime."""
from math import prod

import numpy as np


def spatial_parameters(shape, kernel, attrs):
    if len(shape) != 4 or len(kernel) != 2 or any(k <= 0 for k in kernel):
        raise ValueError("Expected NCHW input and a positive 2-D kernel")
    strides = tuple(attrs.get("strides", (1, 1)))
    pads = tuple(attrs.get("pads", (0, 0, 0, 0)))
    if len(strides) != 2 or any(s <= 0 for s in strides):
        raise ValueError("Expected two positive strides")
    if len(pads) != 4 or any(p < 0 for p in pads):
        raise ValueError("Expected four nonnegative pads")
    if tuple(attrs.get("dilations", (1, 1))) != (1, 1):
        raise NotImplementedError("Only dilation=1 is supported")
    auto_pad = attrs.get("auto_pad", "NOTSET")
    if auto_pad in {"SAME_UPPER", "SAME_LOWER"}:
        total = [max(0, ((size + stride - 1) // stride - 1) * stride + k - size)
                 for size, stride, k in zip(shape[2:], strides, kernel)]
        before = [p // 2 if auto_pad == "SAME_UPPER" else (p + 1) // 2
                  for p in total]
        pads = (*before, *(p - b for p, b in zip(total, before)))
    elif auto_pad == "VALID":
        pads = (0, 0, 0, 0)
    elif auto_pad != "NOTSET":
        raise ValueError("Unsupported auto_pad")
    output = tuple((size + pads[i] + pads[i + 2] - k) // stride + 1
                   for i, (size, k, stride) in enumerate(zip(shape[2:], kernel, strides)))
    if any(size <= 0 for size in output):
        raise ValueError("Spatial output dimensions must be positive")
    return strides, pads, output


def infer_shape(op, shapes, attrs):
    if op == "Conv":
        if len(shapes) not in (2, 3) or len(shapes[1]) != 4:
            raise ValueError("Conv requires input, OIHW weights, and optional bias")
        if attrs.get("group", 1) != 1:
            raise NotImplementedError("Only group=1 Conv is supported")
        x, w = shapes[:2]
        kernel = tuple(attrs.get("kernel_shape", w[2:]))
        _, _, spatial = spatial_parameters(x, kernel, attrs)
        if kernel != w[2:] or x[1] != w[1]:
            raise ValueError("Conv kernel or channel mismatch")
        if len(shapes) == 3 and shapes[2] != (w[0],):
            raise ValueError("Conv bias must have one value per output channel")
        return (x[0], w[0], *spatial)
    if op == "MaxPool":
        if len(shapes) != 1:
            raise ValueError("MaxPool requires one input")
        if attrs.get("ceil_mode", 0) or attrs.get("storage_order", 0):
            raise NotImplementedError("Only floor-mode, row-major MaxPool is supported")
        _, _, spatial = spatial_parameters(shapes[0], tuple(attrs["kernel_shape"]), attrs)
        return (*shapes[0][:2], *spatial)
    binary = {"Add", "Sub", "Mul", "Div", "AddRelu"}
    unary = {"Relu", "Sigmoid", "Softmax", "Identity", "Reshape", "Transpose"}
    expected = 2 if op in binary or op == "MatMul" else 1
    if op == "Concat":
        if not shapes:
            raise ValueError("Concat needs inputs")
    elif op in binary | unary | {"MatMul", "ReduceMean"}:
        if len(shapes) != expected:
            raise ValueError(f"{op}: expected {expected} inputs")
    else:
        raise NotImplementedError(op)
    if op in binary:
        return np.broadcast_shapes(*shapes)
    if op == "MatMul":
        a, b = shapes
        if len(a) != 2 or len(b) != 2 or a[1] != b[0]:
            raise ValueError("Only rank-2 compatible MatMul is supported")
        return (a[0], b[1])
    s = shapes[0]
    if op == "Reshape":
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
    if op == "Transpose":
        axes = tuple(attrs.get("perm", reversed(range(len(s)))))
        if sorted(axes) != list(range(len(s))):
            raise ValueError("Invalid transpose permutation")
        return tuple(s[i] for i in axes)
    if op in {"Concat", "Softmax", "ReduceMean"}:
        axis = int(attrs.get("axis", -1))
        if not -len(s) <= axis < len(s):
            raise ValueError("Invalid axis")
        axis %= len(s)
        if op in {"Softmax", "ReduceMean"} and s[axis] == 0:
            raise ValueError("Empty reduction axis")
        if op == "Concat":
            if any(len(t) != len(s) or any(t[i] != s[i] for i in range(len(s)) if i != axis)
                   for t in shapes):
                raise ValueError("Concat shape mismatch")
            return tuple(sum(t[i] for t in shapes) if i == axis else s[i] for i in range(len(s)))
        if op == "ReduceMean":
            return tuple(1 if i == axis else n for i, n in enumerate(s)
                         if i != axis or attrs.get("keepdims", True))
    return s


class KernelRegistry:
    def __init__(self):
        self.kernels = {}
        for name, func in {"Add": np.add, "Sub": np.subtract, "Mul": np.multiply,
                           "Div": np.divide, "MatMul": np.matmul}.items():
            self.kernels[name] = lambda xs, out, attrs, fn=func: fn(*xs, out=out)
        self.kernels.update({
            "Identity": lambda xs, out, a: np.copyto(out, xs[0]),
            "Relu": lambda xs, out, a: np.maximum(xs[0], 0, out=out),
            "Reshape": lambda xs, out, a: np.copyto(out, xs[0].reshape(out.shape)),
            "Transpose": lambda xs, out, a: np.copyto(out, xs[0].transpose(a.get("perm"))),
            "Concat": lambda xs, out, a: np.concatenate(xs, axis=a.get("axis", -1), out=out),
            "ReduceMean": lambda xs, out, a: np.mean(xs[0], axis=a.get("axis", -1),
                                                       keepdims=a.get("keepdims", True), out=out),
            "AddRelu": self.add_relu, "Sigmoid": self.sigmoid, "Softmax": self.softmax,
            "Conv": self.conv, "MaxPool": self.max_pool,
        })  # ty: ignore[no-matching-overload]

    @staticmethod
    def add_relu(xs, out, attrs):
        np.add(*xs, out=out)
        np.maximum(out, 0, out=out)

    @staticmethod
    def sigmoid(xs, out, attrs):
        # Stable expression, may allocate untracked NumPy temporaries.
        np.copyto(out, np.exp(-np.logaddexp(np.float32(0), -xs[0])))

    @staticmethod
    def softmax(xs, out, attrs):
        axis = attrs.get("axis", -1)
        np.subtract(xs[0], np.max(xs[0], axis=axis, keepdims=True), out=out)
        np.exp(out, out=out)
        np.divide(out, np.sum(out, axis=axis, keepdims=True), out=out)

    @staticmethod
    def spatial_windows(x, kernel, attrs, padding_value):
        strides, pads, spatial = spatial_parameters(x.shape, kernel, attrs)
        if any(pads):
            x = np.pad(x, ((0, 0), (0, 0), (pads[0], pads[2]), (pads[1], pads[3])),
                       constant_values=padding_value)
        windows = np.lib.stride_tricks.sliding_window_view(x, kernel, axis=(2, 3))
        return windows[:, :, :spatial[0] * strides[0]:strides[0],
                       :spatial[1] * strides[1]:strides[1]]

    @staticmethod
    def conv(xs, out, attrs):
        windows = KernelRegistry.spatial_windows(xs[0], xs[1].shape[2:], attrs, 0)
        np.einsum("nchwkl,ockl->nohw", windows, xs[1], out=out, optimize=True)
        if len(xs) == 3:
            np.add(out, xs[2].reshape(1, -1, 1, 1), out=out)

    @staticmethod
    def max_pool(xs, out, attrs):
        windows = KernelRegistry.spatial_windows(xs[0], tuple(attrs["kernel_shape"]),
                                                attrs, -np.inf)
        np.max(windows, axis=(-2, -1), out=out)

    def execute(self, node, inputs, out):
        self.kernels[node.op](inputs, out, node.attrs)
