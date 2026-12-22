"""Linear algebra, layout, and reduction kernels: ``kernel(inputs, out, attrs)``."""
import numpy as np


def matmul(xs, out, attrs):
    np.matmul(*xs, out=out)


def identity(xs, out, attrs):
    np.copyto(out, xs[0])


def reshape(xs, out, attrs):
    # Always copies into the planned output instead of aliasing the input buffer.
    np.copyto(out, xs[0].reshape(out.shape))


def transpose(xs, out, attrs):
    np.copyto(out, xs[0].transpose(attrs.get("perm")))


def concat(xs, out, attrs):
    np.concatenate(xs, axis=attrs.get("axis", -1), out=out)


def reduce_mean(xs, out, attrs):
    np.mean(xs[0], axis=attrs.get("axis", -1), keepdims=attrs.get("keepdims", True), out=out)


def softmax(xs, out, attrs):
    axis = attrs.get("axis", -1)
    np.subtract(xs[0], np.max(xs[0], axis=axis, keepdims=True), out=out)
    np.exp(out, out=out)
    np.divide(out, np.sum(out, axis=axis, keepdims=True), out=out)
