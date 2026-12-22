"""NCHW kernels: convolution, pooling, batch normalization, and resize.

Convolution and pooling are built on ``sliding_window_view``: a zero-copy view of
shape (N, C, outH, outW, kH, kW) over the (padded) input. Padding, dilation, and
ceil-mode overflow are handled once in ``spatial_windows``.
"""
import numpy as np

from ..ir.shape_inference import spatial_parameters

F32 = np.float32


def spatial_windows(x, kernel, attrs, value, extra_value=None):
    """Windows of shape (N, C, outH, outW, kH, kW).

    ``value`` fills the explicit pads; ``extra_value`` fills the extra bottom/right
    rows that ceil_mode may need beyond them (defaults to ``value``).
    """
    strides, pads, dilations, out_hw = spatial_parameters(x.shape, kernel, attrs)
    effective = [(k - 1) * d + 1 for k, d in zip(kernel, dilations)]
    extra = [max(0, (o - 1) * s + e - (n + pads[i] + pads[i + 2]))
             for i, (o, s, e, n) in enumerate(zip(out_hw, strides, effective, x.shape[2:]))]
    if any(pads):
        x = np.pad(x, ((0, 0), (0, 0), (pads[0], pads[2]), (pads[1], pads[3])), constant_values=value)
    if any(extra):
        x = np.pad(x, ((0, 0), (0, 0), (0, extra[0]), (0, extra[1])),
                   constant_values=value if extra_value is None else extra_value)
    windows = np.lib.stride_tricks.sliding_window_view(x, effective, axis=(2, 3))
    return windows[:, :, :out_hw[0] * strides[0]:strides[0], :out_hw[1] * strides[1]:strides[1],
                   ::dilations[0], ::dilations[1]]


def conv(xs, out, attrs):
    x, w = xs[0], xs[1]
    group = attrs.get("group", 1)
    windows = spatial_windows(x, w.shape[2:], attrs, 0)
    n, c, oh, ow, kh, kw = windows.shape
    o = w.shape[0]
    if group == 1:
        # einsum lowers this to im2col + one BLAS matrix multiply.
        np.einsum("nchwkl,ockl->nohw", windows, w, out=out, optimize=True)
    elif group == c == o:
        # Depthwise (MobileNet, EfficientNet): one filter per channel, so
        # accumulate kH*kW shifted products instead of a matrix multiply.
        out.fill(0)
        for i in range(kh):
            for j in range(kw):
                out += windows[..., i, j] * w[:, 0, i, j][None, :, None, None]
    else:
        cg, og = c // group, o // group
        grouped = out.reshape(n, group, og, oh, ow)
        for g in range(group):
            np.einsum("nchwkl,ockl->nohw", windows[:, g * cg:(g + 1) * cg],
                      w[g * og:(g + 1) * og], out=grouped[:, g], optimize=True)
    if len(xs) == 3:
        out += xs[2].reshape(1, -1, 1, 1)


def max_pool(xs, out, attrs):
    windows = spatial_windows(xs[0], tuple(attrs["kernel_shape"]), attrs, -np.inf)
    np.max(windows, axis=(-2, -1), out=out)


def average_pool(xs, out, attrs):
    kernel = tuple(attrs["kernel_shape"])
    np.sum(spatial_windows(xs[0], kernel, attrs, 0), axis=(-2, -1), out=out)
    # Divisor per output pixel: count real pixels, plus explicit pads when
    # count_include_pad=1. ceil_mode overflow is never counted.
    ones = np.ones((1, 1, *xs[0].shape[2:]), F32)
    include = F32(1 if attrs.get("count_include_pad", 0) else 0)
    counts = spatial_windows(ones, kernel, attrs, include, extra_value=0).sum(axis=(-2, -1))
    out /= counts


def global_average_pool(xs, out, attrs):
    np.mean(xs[0], axis=(2, 3), keepdims=True, out=out)


def batch_norm(xs, out, attrs):
    """Inference form: y = x * a + (B - mean * a) with a = scale / sqrt(var + eps)."""
    x, scale, bias, mean, var = xs
    a = scale / np.sqrt(var + F32(attrs.get("epsilon", 1e-5)))
    np.multiply(x, a.reshape(1, -1, 1, 1), out=out)
    out += (bias - mean * a).reshape(1, -1, 1, 1)


def _source_coords(out_len, in_len, scale, mode):
    """Map output pixels back to input coordinates (ONNX coordinate_transformation_mode)."""
    o = np.arange(out_len, dtype=np.float64)
    if mode == "asymmetric":
        return o / scale
    if mode == "align_corners":
        return o * (in_len - 1) / (out_len - 1) if out_len > 1 else np.zeros(out_len)
    if mode == "pytorch_half_pixel" and out_len == 1:
        return np.zeros(out_len)
    if mode in ("half_pixel", "pytorch_half_pixel"):
        return (o + 0.5) / scale - 0.5
    raise NotImplementedError(f"Resize coordinate_transformation_mode={mode}")


NEAREST_ROUNDING = {
    "round_prefer_floor": lambda c: np.ceil(c - 0.5),
    "round_prefer_ceil": lambda c: np.floor(c + 0.5),
    "floor": np.floor,
    "ceil": np.ceil,
}


def resize(xs, out, attrs):
    """Upsample/downsample H and W: nearest neighbor or bilinear."""
    x = xs[0]
    (h, w), mode = x.shape[2:], attrs.get("coordinate_transformation_mode", "half_pixel")
    ch, cw = (_source_coords(o, n, s, mode) for o, n, s in zip(out.shape[2:], (h, w), attrs["scales"]))
    if attrs.get("mode", "nearest") == "nearest":
        rounding = NEAREST_ROUNDING[attrs.get("nearest_mode", "round_prefer_floor")]
        ih = np.clip(rounding(ch), 0, h - 1).astype(np.int64)
        iw = np.clip(rounding(cw), 0, w - 1).astype(np.int64)
        np.copyto(out, x[:, :, ih[:, None], iw[None, :]])
        return
    # Bilinear: interpolate along H, then along W, clamping at the borders.
    ch, cw = np.clip(ch, 0, h - 1), np.clip(cw, 0, w - 1)
    h0, w0 = np.floor(ch).astype(np.int64), np.floor(cw).astype(np.int64)
    h1, w1 = np.minimum(h0 + 1, h - 1), np.minimum(w0 + 1, w - 1)
    fh, fw = (ch - h0).astype(F32)[:, None], (cw - w0).astype(F32)
    rows = x[:, :, h0, :] * (1 - fh) + x[:, :, h1, :] * fh
    np.copyto(out, rows[..., w0] * (1 - fw) + rows[..., w1] * fw)
