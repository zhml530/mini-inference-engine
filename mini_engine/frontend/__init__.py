"""Stage 7 — Frontend: model importers. ``load_onnx`` requires the optional onnx package."""


def load_onnx(path, input_shapes=None, default_batch=1):
    """Load an ONNX model as an engine Graph; see ``onnx_importer.load_onnx``."""
    from .onnx_importer import load_onnx as _load_onnx
    return _load_onnx(path, input_shapes=input_shapes, default_batch=default_batch)


__all__ = ["load_onnx"]
