"""Optional: generates a tiny ONNX model locally, then imports it."""
from pathlib import Path

import numpy as np

from mini_engine import InferenceSession
from mini_engine.frontend import load_onnx


def main():
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    w = np.arange(12, dtype=np.float32).reshape(3, 4) / 10
    g = helper.make_graph([
        helper.make_node("MatMul", ["x", "w"], ["a"]),
        helper.make_node("Relu", ["a"], ["y"]),
    ], "demo", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
       [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])],
       [numpy_helper.from_array(w, "w")])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    Path("artifacts").mkdir(exist_ok=True)
    onnx.save(m, "artifacts/demo.onnx")
    inputs = np.arange(6, dtype=np.float32).reshape(2, 3)-3
    s = InferenceSession(load_onnx("artifacts/demo.onnx"))
    np.testing.assert_allclose(s.run({"x": inputs})["y"], np.maximum(inputs@w, 0))
    print("ONNX fixture matches NumPy")


if __name__ == "__main__":
    main()
