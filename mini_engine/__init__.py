"""Mini Inference Engine: a teaching-oriented graph compiler and NumPy CPU runtime.

Packages, in the order a model flows through them:

    frontend  ->  ir  ->  passes  ->  memory  ->  runtime (uses kernels)
    (import)     (graph)  (optimize)  (plan)      (execute)       analysis: cost / critical path
"""
from .ir import Edge, Graph, Node, TensorType, infer_types
from .runtime import InferenceSession

__version__ = "0.1.0"
__all__ = ["Edge", "Graph", "Node", "TensorType", "InferenceSession", "infer_types", "__version__"]
