import unittest

import numpy as np

from examples.models import model
from mini_engine import Graph, InferenceSession, Node, TensorType
from mini_engine.passes import PassManager, constant_folding, cse, dce, fold_batchnorm, fusion


class TestPasses(unittest.TestCase):
    def test_default_pipeline(self):
        g, _, _ = model()
        optimized, report = PassManager().run(g)
        names = [n.output for n in optimized.nodes]
        self.assertLess(len(names), len(g.nodes))
        for removed in ("duplicate", "dead", "scale"):
            self.assertNotIn(removed, names)
        self.assertEqual([r[0] for r in report],
                         ["constant_folding", "fold_batchnorm", "cse", "dce", "fusion", "dce"])
        self.assertEqual(len(g.nodes), 9)  # the input graph is left untouched

    def test_constant_folding_chains(self):
        g = Graph({"x": TensorType((2,))}, {"c": np.ones(2, np.float32)}, [
            Node("Add", ("c", "c"), "two"), Node("Mul", ("two", "two"), "four"),
            Node("Add", ("x", "four"), "y")], ("y",))
        constant_folding(g)
        self.assertEqual([n.output for n in g.nodes], ["y"])
        np.testing.assert_array_equal(g.constants["four"], [4, 4])
        self.assertIsNone(g.in_edges(g.producer("y"))[1].src)

    def test_cse_rewires_consumers(self):
        g = Graph({"x": TensorType((2,))}, {}, [
            Node("Relu", ("x",), "a"), Node("Relu", ("x",), "b"), Node("Add", ("a", "b"), "y")], ("y",))
        cse(g)
        y = g.producer("y")
        self.assertEqual(y.inputs, ("a", "a"))
        self.assertEqual([e.dst for e in g.out_edges(g.producer("a"))], [y, y])
        self.assertIsNone(g.producer("b"))

    def test_dce_drops_unreachable_nodes_and_constants(self):
        g = Graph({"x": TensorType((2,))}, {"w": np.ones(2, np.float32)}, [
            Node("Mul", ("x", "w"), "dead"), Node("Relu", ("x",), "y")], ("y",))
        dce(g)
        self.assertEqual([n.output for n in g.nodes], ["y"])
        self.assertEqual(g.constants, {})

    def test_fold_batchnorm_into_conv(self):
        rng = np.random.default_rng(1)
        consts = {"w": rng.standard_normal((4, 3, 3, 3)).astype(np.float32),
                  "s": rng.standard_normal(4).astype(np.float32),
                  "b": rng.standard_normal(4).astype(np.float32),
                  "m": rng.standard_normal(4).astype(np.float32),
                  "v": rng.random(4).astype(np.float32) + 0.5}
        g = Graph({"x": TensorType((1, 3, 8, 8))}, consts, [
            Node("Conv", ("x", "w"), "c", {"pads": [1, 1, 1, 1]}),
            Node("BatchNormalization", ("c", "s", "b", "m", "v"), "y", {"epsilon": 1e-3})], ("y",))
        x = rng.standard_normal((1, 3, 8, 8)).astype(np.float32)
        expected = InferenceSession(g, optimize=False).run({"x": x})["y"]
        fold_batchnorm(g)
        self.assertEqual([(n.op, n.output) for n in g.nodes], [("Conv", "y")])
        np.testing.assert_allclose(InferenceSession(g, optimize=False).run({"x": x})["y"], expected,
                                   rtol=1e-4, atol=1e-5)

    def test_fusion_requires_single_consumer(self):
        h = Graph({"x": TensorType((2,))}, {"c": np.ones(2, np.float32)},
                  [Node("Add", ("x", "c"), "a"), Node("Relu", ("a",), "y")], ("y",))
        fusion(h)
        self.assertEqual([(n.op, n.inputs) for n in h.nodes], [("AddRelu", ("x", "c"))])
        shared = Graph({"x": TensorType((2,))}, {"c": np.ones(2, np.float32)},
                       [Node("Add", ("x", "c"), "a"), Node("Relu", ("a",), "r"),
                        Node("Add", ("a", "r"), "y")], ("y",))
        fusion(shared)
        self.assertEqual([n.op for n in shared.nodes], ["Add", "Relu", "Add"])


if __name__ == "__main__":
    unittest.main()
