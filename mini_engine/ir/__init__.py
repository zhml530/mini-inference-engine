"""Stage 1 — Graph IR: tensors, nodes, in/out edges, and shape inference."""
from .graph import Edge, Graph, Node
from .shape_inference import infer_shape, infer_types, spatial_parameters
from .tensor import TensorType
from .visualize import to_mermaid

__all__ = ["Edge", "Graph", "Node", "TensorType", "infer_shape", "infer_types",
           "spatial_parameters", "to_mermaid"]
