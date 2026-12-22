"""Linear algebra, layout, reduction, and softmax kernels: ``kernel(inputs, out, attrs)``.

Layout ops (Reshape, Transpose, Slice, ...) always copy into the planned output
instead of aliasing the input buffer; this keeps memory planning simple.
"""
import numpy as np


def matmul(xs, out, attrs):
    np.matmul(*xs, out=out)


def gemm(xs, out, attrs):
    """Y = alpha * A' @ B' + beta * C; the classifier head of most CNN exports."""
    a = xs[0].T if attrs.get("transA") else xs[0]
    b = xs[1].T if attrs.get("transB") else xs[1]
    np.matmul(a, b, out=out)
    out *= np.float32(attrs.get("alpha", 1.0))
    if len(xs) == 3:
        out += xs[2] * np.float32(attrs.get("beta", 1.0))


def identity(xs, out, attrs):
    np.copyto(out, xs[0])


def reshape(xs, out, attrs):
    np.copyto(out, xs[0].reshape(out.shape))


def transpose(xs, out, attrs):
    np.copyto(out, xs[0].transpose(attrs.get("perm")))


def concat(xs, out, attrs):
    np.concatenate(xs, axis=attrs.get("axis", -1), out=out)


def slice_(xs, out, attrs):
    index = [slice(None)] * xs[0].ndim
    for start, end, axis, step in zip(attrs["starts"], attrs["ends"], attrs["axes"], attrs["steps"]):
        index[axis] = slice(start, end, step)
    np.copyto(out, xs[0][tuple(index)])


def reduce_mean(xs, out, attrs):
    axes = attrs.get("axes")
    np.mean(xs[0], axis=None if axes is None else tuple(axes),
            keepdims=attrs.get("keepdims", True), out=out)


def softmax(xs, out, attrs):
    x, axis = xs[0], attrs.get("axis", -1) % xs[0].ndim
    if attrs.get("coerce_2d"):  # ONNX opset < 13: normalize the flattened trailing block
        x, axis = x.reshape(int(np.prod(x.shape[:axis])), -1), 1
    y = out.reshape(x.shape)
    np.subtract(x, np.max(x, axis=axis, keepdims=True), out=y)
    np.exp(y, out=y)
    np.divide(y, np.sum(y, axis=axis, keepdims=True), out=y)
