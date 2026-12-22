import unittest
from contextlib import redirect_stdout
from io import StringIO

import numpy as np

from examples.models import model
from mini_engine import Graph, InferenceSession, Node, TensorType
from mini_engine.analysis import critical_path


class TestRuntime(unittest.TestCase):
    def test_formatted_plans_with_long_names(self):
        name = "a_tensor_name_longer_than_the_old_fixed_column_width"
        graph = Graph({"x": TensorType((2,))}, {},
                      [Node("Relu", ("x",), name)], (name,))
        session = InferenceSession(graph)
        original_plan = session.execution_plan()
        for method in (session.print_execution_plan, session.print_memory_plan):
            with self.subTest(method=method.__name__):
                output = StringIO()
                with redirect_stdout(output):
                    method()
                lines = output.getvalue().splitlines()
                header, row = lines[1], lines[3]
                self.assertIn(name, row)
                self.assertEqual([i for i, c in enumerate(header) if c == "|"],
                                 [i for i, c in enumerate(row) if c == "|"])
                self.assertNotIn("{", row)
        self.assertEqual(session.execution_plan(), original_plan)

    def test_formatted_plans_without_nodes_and_without_static_offsets(self):
        graph = Graph({}, {"y": np.ones((2,), np.float32)}, [], ("y",))
        with redirect_stdout(StringIO()) as output:
            session = InferenceSession(graph)
            session.print_execution_plan()
            session.print_memory_plan()
        self.assertIn("Planned capacity: 0 bytes", output.getvalue())
        graph, _, _ = model()
        with redirect_stdout(StringIO()) as output:
            InferenceSession(graph, memory_strategy="naive", executor="parallel").print_execution_plan()
        rows = output.getvalue().splitlines()[3:]
        self.assertTrue(rows)
        self.assertTrue(all(row.split("|")[-1].strip() == "-" for row in rows))

    def test_all_strategies(self):
        graph, feeds, ref = model()
        for opt in (True, False):
            for strategy in ("naive", "dynamic_arena", "static_plan"):
                s = InferenceSession(graph, optimize=opt, memory_strategy=strategy)
                y = s.run(feeds)["y"]
                np.testing.assert_allclose(y, ref, rtol=1e-5, atol=1e-6)
                saved = y.copy()
                s.run({"x": feeds["x"] * 3})
                np.testing.assert_array_equal(y, saved)
                if strategy == "dynamic_arena":
                    self.assertEqual(s.metrics["in_use_bytes"], 0)
                    self.assertEqual(s.metrics["backing_allocations"], 0)

    def test_parallel(self):
        graph, feeds, ref = model()
        s = InferenceSession(graph, memory_strategy="naive", executor="parallel")
        np.testing.assert_allclose(s.run(feeds)["y"], ref, rtol=1e-5, atol=1e-6)
        with self.assertRaises(ValueError):
            InferenceSession(graph, executor="parallel")

    def test_feed_validation(self):
        g, f, _ = model()
        with self.assertRaises(ValueError):
            InferenceSession(g).run({"x": f["x"].astype(np.float64)})

    def test_layout_ops_and_critical_path(self):
        g = Graph({"x": TensorType((2, 3))}, {}, [
            Node("Transpose", ("x",), "a", {"perm": [1, 0]}),
            Node("Reshape", ("a",), "b", {"shape": [6]}),
            Node("Concat", ("b", "b"), "c", {"axis": 0}),
            Node("ReduceMean", ("c",), "y", {"axes": [0], "keepdims": False}),
        ], ("y",))
        x = np.arange(6, dtype=np.float32).reshape(2, 3)
        np.testing.assert_allclose(InferenceSession(g).run({"x": x})["y"], x.mean())
        self.assertEqual(critical_path(g, {"a": 2, "b": 3, "c": 1, "y": 5}), (11, ["a","b","c","y"]))

    def test_constant_graph(self):
        g = Graph({}, {"x": np.ones((2,), np.float32)}, [Node("Add", ("x", "x"), "y")], ("y",))
        s = InferenceSession(g)
        self.assertEqual(s.graph.nodes, [])
        np.testing.assert_array_equal(s.run({})["y"], [2, 2])


if __name__ == "__main__":
    unittest.main()
