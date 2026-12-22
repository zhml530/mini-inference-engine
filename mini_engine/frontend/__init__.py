"""Stage 7 — Frontend: model importers. ``load_onnx`` requires the optional onnx package."""


def load_onnx(path):
    from .onnx_importer import load_onnx as _load_onnx
    return _load_onnx(path)


__all__ = ["load_onnx"]
