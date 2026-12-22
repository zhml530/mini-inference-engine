"""NCHW spatial kernels (Conv, MaxPool) built on sliding-window views."""
import numpy as np

from ..ir.shape_inference import spatial_parameters


def spatial_windows(x, kernel, attrs, padding_value):
    """View of shape (N, C, outH, outW, kH, kW); padding is materialized when needed."""
    strides, pads, spatial = spatial_parameters(x.shape, kernel, attrs)
    if any(pads):
        x = np.pad(x, ((0, 0), (0, 0), (pads[0], pads[2]), (pads[1], pads[3])),
                   constant_values=padding_value)
    windows = np.lib.stride_tricks.sliding_window_view(x, kernel, axis=(2, 3))
    return windows[:, :, :spatial[0] * strides[0]:strides[0],
                   :spatial[1] * strides[1]:strides[1]]


def conv(xs, out, attrs):
    windows = spatial_windows(xs[0], xs[1].shape[2:], attrs, 0)
    np.einsum("nchwkl,ockl->nohw", windows, xs[1], out=out, optimize=True)
    if len(xs) == 3:
        np.add(out, xs[2].reshape(1, -1, 1, 1), out=out)


def max_pool(xs, out, attrs):
    windows = spatial_windows(xs[0], tuple(attrs["kernel_shape"]), attrs, -np.inf)
    np.max(windows, axis=(-2, -1), out=out)
