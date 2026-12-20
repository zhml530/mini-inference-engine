import numpy as np

from mini_engine import Graph, Node, TensorType


def model(batch=32, width=128, seed=42):
    rng = np.random.default_rng(seed)
    w = rng.normal(0, .1, (width, width)).astype(np.float32)
    b = rng.normal(0, .1, (width,)).astype(np.float32)
    x = rng.normal(size=(batch, width)).astype(np.float32)
    constants = {"w": w, "b": b, "two": np.array(2, np.float32), "half": np.array(.5, np.float32)}
    graph = Graph({"x": TensorType(x.shape)}, constants, [
        Node("MatMul", ("x", "w"), "a"),
        Node("Mul", ("two", "half"), "scale"),
        Node("Add", ("a", "b"), "b1"),
        Node("Add", ("a", "b"), "duplicate"),
        Node("Relu", ("b1",), "relu"),
        Node("Sigmoid", ("duplicate",), "sigmoid"),
        Node("Mul", ("a", "scale"), "dead"),
        Node("Add", ("relu", "sigmoid"), "joined"),
        Node("Softmax", ("joined",), "y", {"axis": -1}),
    ], ("y",))
    v = x @ w + b
    z = np.maximum(v, 0) + np.exp(-np.logaddexp(0, -v))
    exp = np.exp(z - z.max(axis=-1, keepdims=True))
    return graph, {"x": x}, exp/exp.sum(axis=-1, keepdims=True)


def memory_model(n=256):
    # A dies after C; D may reuse A's physical offset. No in-place aliasing.
    x = np.linspace(-2, 2, n, dtype=np.float32)
    graph = Graph({"x": TensorType((n,))}, {}, [
        Node("Relu", ("x",), "A"),
        Node("Sigmoid", ("A",), "B"),
        Node("Identity", ("A",), "C"),
        Node("Add", ("B", "C"), "D"),
        Node("Relu", ("D",), "Y"),
    ], ("Y",))
    a = np.maximum(x, 0)
    return graph, {"x": x}, np.maximum(np.exp(-np.logaddexp(0, -a)) + a, 0)
