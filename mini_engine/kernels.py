"""Kernel registry + shape contracts. Outputs are allocated by the runtime."""
from math import prod
import numpy as np


def infer_shape(op, shapes, attrs):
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
        })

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

    def execute(self, node, inputs, out):
        self.kernels[node.op](inputs, out, node.attrs)
