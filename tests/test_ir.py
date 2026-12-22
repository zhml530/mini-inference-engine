import unittest

import numpy as np

from examples.models import memory_model
from mini_engine import Graph, Node, TensorType, infer_types


class TestEdges(unittest.TestCase):
    def setUp(self):
        self.graph, _, _ = memory_model()
        self.node = {n.output: n for n in self.graph.nodes}

    def test_in_edges_follow_input_slots(self):
        g, n = self.graph, self.node
        (x_edge,) = g.in_edges(n["A"])
        self.assertIsNone(x_edge.src)  # graph input: no producer node
        self.assertEqual((x_edge.value, x_edge.slot), ("x", 0))
        self.assertEqual([(e.src, e.value, e.slot) for e in g.in_edges(n["D"])],
                         [(n["B"], "B", 0), (n["C"], "C", 1)])

    def test_out_edges_list_every_consumer(self):
        g, n = self.graph, self.node
        self.assertEqual([e.dst for e in g.out_edges(n["A"])], [n["B"], n["C"]])
        self.assertEqual(g.out_edges(n["Y"]), [])  # graph outputs are not edges
        self.assertEqual(g.successors(n["A"]), [n["B"], n["C"]])
        self.assertEqual(g.predecessors(n["D"]), [n["B"], n["C"]])
        self.assertIs(g.producer("A"), n["A"])
        self.assertIsNone(g.producer("x"))

    def test_repeated_input_gives_one_edge_per_slot(self):
        g = Graph({"x": TensorType((2,))}, {}, [
            Node("Relu", ("x",), "a"), Node("Add", ("a", "a"), "y")], ("y",))
        a = g.producer("a")
        self.assertEqual([e.slot for e in g.out_edges(a)], [0, 1])
        self.assertEqual(g.successors(a), [g.producer("y")])
        self.assertEqual([n.output for n in g.ordered()], ["a", "y"])

    def test_mutations_keep_both_directions_in_sync(self):
        g, n = self.graph, self.node
        g.replace_all_uses("C", "A")  # D = B + A
        self.assertEqual(n["D"].inputs, ("B", "A"))
        self.assertEqual(g.out_edges(n["C"]), [])
        self.assertIn(n["D"], g.successors(n["A"]))
        with self.assertRaises(ValueError):
            g.remove_node(n["A"])  # still used by B and D
        g.remove_node(n["C"])
        g.replace_node(n["Y"], Node("Identity", ("D",), "Y"))
        g.validate()
        self.assertEqual([x.op for x in g.ordered()], ["Relu", "Sigmoid", "Add", "Identity"])

    def test_removed_producer_turns_edges_into_source_edges(self):
        g, n = self.graph, self.node
        g.constants["A"] = np.zeros(256, np.float32)
        g.remove_node(n["A"])
        self.assertTrue(all(e.src is None for e in g.uses("A")))
        self.assertEqual(len(g.uses("A")), 2)
        g.validate()


class TestValidation(unittest.TestCase):
    def test_cycle_and_undefined_values(self):
        with self.assertRaisesRegex(ValueError, "cycle"):
            Graph({}, {}, [Node("Relu", ("b",), "a"), Node("Relu", ("a",), "b")], ("a",)).ordered()
        with self.assertRaisesRegex(ValueError, "Undefined"):
            Graph({}, {}, [Node("Relu", ("missing",), "a")], ("a",))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            Graph({"x": TensorType((1,))}, {}, [Node("Relu", ("x",), "x")], ("x",))
        g = Graph({"x": TensorType((1,))}, {}, [], ("x",))
        with self.assertRaisesRegex(ValueError, "Undefined"):
            g.add_node(Node("Relu", ("nope",), "y"))

    def test_nodes_may_be_listed_out_of_order(self):
        g = Graph({"x": TensorType((2,))}, {}, [
            Node("Relu", ("a",), "y"), Node("Relu", ("x",), "a")], ("y",))
        self.assertEqual([n.output for n in g.ordered()], ["a", "y"])


class TestShapeInference(unittest.TestCase):
    def test_layout_and_reduction_shapes(self):
        g = Graph({"x": TensorType((2, 3))}, {}, [
            Node("Transpose", ("x",), "a", {"perm": [1, 0]}),
            Node("Reshape", ("a",), "b", {"shape": [6]}),
            Node("Concat", ("b", "b"), "c", {"axis": 0}),
            Node("ReduceMean", ("c",), "y", {"axes": [0], "keepdims": False}),
        ], ("y",))
        types = infer_types(g)
        self.assertEqual(types["a"].shape, (3, 2))
        self.assertEqual(types["c"].shape, (12,))
        self.assertEqual(types["y"].shape, ())


if __name__ == "__main__":
    unittest.main()
