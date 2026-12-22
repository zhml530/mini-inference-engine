"""Elementwise kernels. Every kernel has the signature ``kernel(inputs, out, attrs)``
and writes its result into the preallocated ``out`` buffer supplied by the runtime."""
import numpy as np


def _binary(ufunc):
    def kernel(xs, out, attrs):
        ufunc(*xs, out=out)  # NumPy broadcasting matches ONNX multidirectional broadcasting
    kernel.__name__ = ufunc.__name__
    return kernel


add = _binary(np.add)
sub = _binary(np.subtract)
mul = _binary(np.multiply)
div = _binary(np.divide)


def relu(xs, out, attrs):
    np.maximum(xs[0], 0, out=out)


def clip(xs, out, attrs):
    """ReLU6 in MobileNet exports is Clip(x, 0, 6)."""
    lo, hi = attrs.get("min"), attrs.get("max")
    np.clip(xs[0], -np.inf if lo is None else lo, np.inf if hi is None else hi, out=out)


def sigmoid(xs, out, attrs):
    # Numerically stable form; may allocate untracked NumPy temporaries.
    np.copyto(out, np.exp(-np.logaddexp(np.float32(0), -xs[0])))


def add_relu(xs, out, attrs):
    """Produced by the fusion pass. Still two ufuncs, but one output buffer."""
    np.add(*xs, out=out)
    np.maximum(out, 0, out=out)
