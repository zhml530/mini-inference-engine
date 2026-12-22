import tempfile
import unittest
from pathlib import Path

import numpy as np

from mini_engine import InferenceSession
from mini_engine.frontend import load_onnx
from mini_engine.ir import infer_shape

try:
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from onnx.reference import ReferenceEvaluator
except ImportError:
    onnx = None


@unittest.skipIf(onnx is None, "Optional ONNX dependency is not installed")
class TestSpatialOnnx(unittest.TestCase):
    def compare(self, op, attrs, bias=False, reference_attrs=None):
        x = np.arange(50, dtype=np.float32).reshape(1, 2, 5, 5) / 10 - 5
        constants = []
        inputs = ["x"]
        if op == "Conv":
            w = np.arange(24, dtype=np.float32).reshape(2, 2, 2, 3) / 24 - 0.5
            constants.append(numpy_helper.from_array(w, "w"))
            inputs.append("w")
            if bias:
                constants.append(numpy_helper.from_array(np.array([0.3, -0.7], np.float32), "b"))
                inputs.append("b")
        model = helper.make_model(
            helper.make_graph([helper.make_node(op, inputs, ["y"], **attrs)], "spatial",
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, x.shape)],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [None] * 4)],
                              constants),
            opset_imports=[helper.make_opsetid("", 12)],
        )
        if reference_attrs is None:
            reference_model = model
        else:
            reference_model = onnx.ModelProto()
            reference_model.CopyFrom(model)
            reference_model.graph.node[0].CopyFrom(
                helper.make_node(op, inputs, ["y"], **reference_attrs))
        expected = ReferenceEvaluator(reference_model).run(None, {"x": x})[0]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.onnx"
            onnx.save(model, path)
            graph = load_onnx(path)
            for strategy in ("naive", "dynamic_arena", "static_plan"):
                actual = InferenceSession(graph, memory_strategy=strategy).run({"x": x})["y"]
                np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)

    def test_conv_padding_strides_and_bias(self):
        for attrs in ({"auto_pad": "SAME_UPPER", "strides": [2, 2]},
                      {"auto_pad": "SAME_LOWER", "strides": [2, 2]},
                      {"pads": [1, 0, 0, 2]},
                      {"auto_pad": "VALID"}):
            with self.subTest(attrs=attrs):
                self.compare("Conv", attrs, bias=True)
        self.compare("Conv", {})

    def test_max_pool_negative_values_and_padding(self):
        for attrs in ({"kernel_shape": [2, 2], "strides": [2, 2]},
                      {"kernel_shape": [2, 2], "strides": [2, 2], "auto_pad": "SAME_UPPER"},
                      {"kernel_shape": [2, 2], "pads": [1, 0, 0, 1]}):
            with self.subTest(attrs=attrs):
                self.compare("MaxPool", attrs)
        # ONNX's reference MaxPool incorrectly floors SAME_LOWER output with stride > 1.
        self.compare("MaxPool",
                     {"kernel_shape": [2, 2], "strides": [2, 2], "auto_pad": "SAME_LOWER"},
                     reference_attrs={"kernel_shape": [2, 2], "strides": [2, 2],
                                      "pads": [1, 1, 0, 0]})

    def test_reject_unsupported_spatial_forms(self):
        for attrs in ({"group": 2}, {"dilations": [2, 1]}):
            with self.assertRaises(NotImplementedError):
                infer_shape("Conv", [(1, 2, 5, 5), (2, 2, 2, 3)], attrs)
        with self.assertRaises(NotImplementedError):
            infer_shape("MaxPool", [(1, 2, 5, 5)], {"kernel_shape": [2, 2], "ceil_mode": 1})
        with self.assertRaises(ValueError):
            infer_shape("Conv", [(1, 2, 5, 5), (2, 1, 2, 3)], {})

    def test_reject_legacy_softmax(self):
        model = helper.make_model(
            helper.make_graph([helper.make_node("Softmax", ["x"], ["y"])], "legacy",
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 10])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 10])]),
            opset_imports=[helper.make_opsetid("", 12)],
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.onnx"
            onnx.save(model, path)
            with self.assertRaisesRegex(NotImplementedError, "Softmax requires opset 13"):
                load_onnx(path)
