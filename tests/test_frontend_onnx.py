"""Operator conformance: every case builds a one-node ONNX model, runs it with the
ONNX reference evaluator and with this engine, and compares the outputs."""
import unittest

import numpy as np

from mini_engine import InferenceSession
from mini_engine.ir.shape_inference import SHAPE_RULES
from mini_engine.kernels import DEFAULT_KERNELS

try:
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from onnx.reference import ReferenceEvaluator

    from mini_engine.frontend import load_onnx
except ImportError:
    onnx = None

RNG = np.random.default_rng(0)


def randn(*shape):
    return RNG.standard_normal(shape).astype(np.float32)


def positive(*shape):
    return (RNG.random(shape) + 0.1).astype(np.float32)


def i64(*values):
    return np.array(values, np.int64)


def legacy_softmax(x, axis):
    """Opset < 13: flatten to 2-D at ``axis`` (the reference evaluator only has opset 13)."""
    flat = x.reshape(int(np.prod(x.shape[:axis])), -1)
    e = np.exp(flat - flat.max(axis=1, keepdims=True))
    return (e / e.sum(axis=1, keepdims=True)).reshape(x.shape)


def case(op, inputs, attrs=None, opset=17, outputs=1, consts=None, name=None, expected=None):
    """``inputs``: runtime float tensors (name -> array); ``consts``: initializers.
    ``expected``: independent NumPy result where the reference evaluator falls short."""
    return dict(op=op, inputs=inputs, consts=consts or {}, attrs=attrs or {},
                opset=opset, outputs=outputs, name=name or op, expected=expected)


X = randn(2, 3, 6, 7)
NO_ROI = np.zeros(0, np.float32)

CASES = [
    # elementwise
    case("Relu", {"x": X}),
    case("Sigmoid", {"x": X}),
    case("Identity", {"x": X}),
    case("Dropout", {"x": X}, opset=13),
    case("Cast", {"x": X}, {"to": TensorProto.FLOAT} if onnx else {}, opset=13),
    case("Add", {"x": X}, consts={"b": randn(7)}),
    case("Sub", {"x": X}, consts={"b": randn(3, 1, 1)}),
    case("Mul", {"x": X, "y": randn(2, 1, 6, 1)}),
    case("Div", {"x": X}, consts={"b": positive(1, 3, 1, 1)}),
    case("Clip", {"x": X}, consts={"lo": np.array(0, np.float32), "hi": np.array(6, np.float32)},
         opset=13),
    case("Clip", {"x": X}, {"min": 0.0, "max": 6.0}, opset=9, name="Clip-attr"),
    # linear algebra, reductions, softmax
    case("MatMul", {"x": randn(2, 3, 4, 5)}, consts={"w": randn(5, 6)}),
    case("MatMul", {"x": randn(4, 5)}, consts={"w": randn(2, 5, 3)}, name="MatMul-batched"),
    case("Gemm", {"x": randn(4, 5)}, {"transB": 1, "alpha": 0.5, "beta": 2.0},
         consts={"w": randn(6, 5), "c": randn(6)}),
    case("Softmax", {"x": X}, {"axis": 1}, opset=11, name="Softmax-legacy",
         expected=[legacy_softmax(X, 1)]),
    case("Softmax", {"x": X}, {"axis": 1}, opset=13),
    case("ReduceMean", {"x": X}, {"axes": [2, 3], "keepdims": 1}, opset=13),
    case("ReduceMean", {"x": X}, {"keepdims": 0}, consts={"axes": i64(-1)}, opset=18,
         name="ReduceMean-18"),
    # convolution, pooling, normalization
    case("Conv", {"x": X}, {"pads": [1, 0, 2, 1], "strides": [2, 1], "dilations": [1, 2]},
         consts={"w": randn(4, 3, 3, 2), "b": randn(4)}),
    case("Conv", {"x": X}, {"auto_pad": "SAME_UPPER", "strides": [2, 2]},
         consts={"w": randn(4, 3, 3, 3)}, name="Conv-same"),
    case("Conv", {"x": X}, {"group": 3, "pads": [1, 1, 1, 1]},
         consts={"w": randn(3, 1, 3, 3), "b": randn(3)}, name="Conv-depthwise"),
    case("Conv", {"x": randn(1, 4, 5, 5)}, {"group": 2},
         consts={"w": randn(6, 2, 2, 2)}, name="Conv-grouped"),
    case("MaxPool", {"x": X}, {"kernel_shape": [3, 3], "strides": [2, 2], "ceil_mode": 1}),
    case("MaxPool", {"x": X}, {"kernel_shape": [2, 2], "pads": [1, 0, 0, 1]}, name="MaxPool-pads"),
    case("MaxPool", {"x": X}, {"kernel_shape": [3, 3], "strides": [2, 2], "auto_pad": "SAME_UPPER"},
         name="MaxPool-same"),
    case("AveragePool", {"x": X}, {"kernel_shape": [3, 3], "pads": [1, 1, 1, 1],
                                   "count_include_pad": 1}),
    case("AveragePool", {"x": X}, {"kernel_shape": [3, 3], "strides": [2, 2], "pads": [1, 1, 1, 1],
                                   "ceil_mode": 1}, name="AveragePool-ceil"),
    case("GlobalAveragePool", {"x": X}),
    case("BatchNormalization", {"x": X}, {"epsilon": 1e-3},
         consts={"s": randn(3), "b": randn(3), "m": randn(3), "v": positive(3)}, opset=15),
    # resize
    case("Resize", {"x": X}, {"mode": "nearest", "coordinate_transformation_mode": "asymmetric",
                              "nearest_mode": "floor"},
         consts={"roi": NO_ROI, "scales": np.array([1, 1, 2, 2], np.float32)}, opset=13,
         name="Resize-nearest"),
    case("Resize", {"x": X}, {"mode": "linear"},
         consts={"roi": NO_ROI, "scales": np.array([1, 1, 2, 1.5], np.float32)}, opset=13,
         name="Resize-bilinear"),
    case("Resize", {"x": X}, {"mode": "linear", "coordinate_transformation_mode": "align_corners"},
         consts={"roi": NO_ROI, "scales": NO_ROI, "sizes": i64(2, 3, 9, 4)}, opset=13,
         name="Resize-align-corners"),
    case("Upsample", {"x": X}, {"mode": "nearest"},
         consts={"scales": np.array([1, 1, 2, 3], np.float32)}, opset=9),
    # layout
    case("Reshape", {"x": X}, consts={"shape": i64(0, -1, 7)}),
    case("Flatten", {"x": X}, {"axis": 2}),
    case("Squeeze", {"x": randn(2, 1, 3, 1)}, consts={"axes": i64(-1)}, opset=13),
    case("Unsqueeze", {"x": randn(2, 3)}, {"axes": [1]}, opset=11),
    case("Transpose", {"x": X}, {"perm": [0, 2, 3, 1]}),
    case("Concat", {"x": randn(2, 3, 4)}, {"axis": -2}, consts={"c": randn(2, 1, 4)}),
    case("Slice", {"x": X}, consts={"s": i64(1, -1), "e": i64(3, -6), "a": i64(1, 3), "st": i64(1, -2)}),
    case("Split", {"x": X}, {"axis": 3}, outputs=2, consts={"split": i64(3, 4)}, opset=13),
    case("Split", {"x": X}, {"axis": 2, "num_outputs": 3}, outputs=3, opset=18, name="Split-18"),
]


def build_model(c):
    inputs = list(c["inputs"]) + list(c["consts"])
    outputs = [f"y{i}" for i in range(c["outputs"])]
    node = helper.make_node(c["op"], inputs, outputs, **c["attrs"])

    def make(output_shapes):
        graph = helper.make_graph(
            [node], c["name"],
            [helper.make_tensor_value_info(k, TensorProto.FLOAT, v.shape) for k, v in c["inputs"].items()],
            [helper.make_tensor_value_info(o, TensorProto.FLOAT, s) for o, s in zip(outputs, output_shapes)],
            [numpy_helper.from_array(v, k) for k, v in c["consts"].items()])
        return helper.make_model(graph, opset_imports=[helper.make_opsetid("", c["opset"])])

    # The checker wants declared output shapes: take them from the reference run.
    try:
        shapes = [y.shape for y in ReferenceEvaluator(make([None] * len(outputs))).run(None, c["inputs"])]
    except Exception:  # reference cannot run it: use the independent result, or any shape
        shapes = [y.shape for y in c["expected"]] if c.get("expected") else [[] for _ in outputs]
    return make(shapes)


@unittest.skipIf(onnx is None, "Optional ONNX dependency is not installed")
class TestOnnxOperators(unittest.TestCase):
    def test_every_engine_op_has_kernel_and_shape_rule(self):
        self.assertEqual(set(SHAPE_RULES), set(DEFAULT_KERNELS))

    def test_operator_conformance(self):
        for c in CASES:
            with self.subTest(case=c["name"]):
                model = build_model(c)
                expected = c["expected"] or ReferenceEvaluator(model).run(None, c["inputs"])
                graph = load_onnx(model)
                for strategy in ("naive", "static_plan"):
                    actual = InferenceSession(graph, memory_strategy=strategy).run(c["inputs"])
                    for i, want in enumerate(expected):
                        np.testing.assert_allclose(actual[f"y{i}"], want, rtol=1e-4, atol=1e-5)

    def test_shape_subgraph_is_folded(self):
        # The pattern PyTorch emits for x.view(x.size(0), -1).
        nodes = [
            helper.make_node("Shape", ["x"], ["s"]),
            helper.make_node("Gather", ["s", "zero"], ["n"], axis=0),
            helper.make_node("Unsqueeze", ["n", "axes"], ["n1"]),
            helper.make_node("Concat", ["n1", "minus_one"], ["shape"], axis=0),
            helper.make_node("Reshape", ["x", "shape"], ["flat"]),
            helper.make_node("Relu", ["flat"], ["y0"]),
        ]
        graph = helper.make_graph(
            nodes, "flatten",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 3, 6, 7])],
            [helper.make_tensor_value_info("y0", TensorProto.FLOAT, ["N", 126])],
            [numpy_helper.from_array(np.array(0, np.int64), "zero"),
             numpy_helper.from_array(i64(0), "axes"), numpy_helper.from_array(i64(-1), "minus_one")])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        g = load_onnx(model, input_shapes={"x": X.shape})
        self.assertEqual([n.op for n in g.nodes], ["Reshape", "Relu"])
        self.assertEqual(g.nodes[0].attrs["shape"], [2, 126])
        y = InferenceSession(g).run({"x": X})["y0"]
        np.testing.assert_array_equal(y, np.maximum(X.reshape(2, -1), 0))
        self.assertEqual(load_onnx(model).inputs["x"].shape, (1, 3, 6, 7))  # default batch

    def test_unsupported_forms_are_reported(self):
        bad = [case("Conv", {"x": randn(1, 2, 5)}, consts={"w": randn(2, 2, 3)}, name="Conv1d"),
               case("Pad", {"x": X}, consts={"p": i64(0, 0, 1, 1, 0, 0, 1, 1)}, opset=13),
               case("TopK", {"x": X}, consts={"k": i64(2)}, outputs=2)]
        for c in bad:
            with self.subTest(case=c["name"]), self.assertRaises(NotImplementedError) as ctx:
                load_onnx(build_model(c))
            self.assertIn(c["op"], str(ctx.exception))

    def test_dynamic_non_batch_dimension_needs_input_shapes(self):
        graph = helper.make_graph(
            [helper.make_node("Relu", ["x"], ["y"])], "dyn",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, "H", "W"])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, "H", "W"])])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        with self.assertRaisesRegex(ValueError, "input_shapes"):
            load_onnx(model)
        self.assertEqual(load_onnx(model, input_shapes={"x": (1, 3, 8, 8)}).inputs["x"].shape,
                         (1, 3, 8, 8))


if __name__ == "__main__":
    unittest.main()
