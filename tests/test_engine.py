import unittest
from contextlib import redirect_stdout
from io import StringIO
import numpy as np
from mini_engine import Graph, Node, TensorType, InferenceSession, infer_types
from mini_engine.memory import Arena, liveness, live_peak, plan_memory, aligned_region
from mini_engine.runtime import critical_path
from examples.models import model, memory_model


class TestEngine(unittest.TestCase):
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

    def test_real_reuse(self):
        graph, feeds, ref = memory_model()
        s = InferenceSession(graph, optimize=False)
        self.assertEqual(s.plan.offsets["A"], s.plan.offsets["D"])
        s.plan.validate()
        s.run(feeds)
        a = np.ndarray((256,), np.float32, buffer=s.static_region, offset=s.plan.offsets["A"])
        d = np.ndarray((256,), np.float32, buffer=s.static_region, offset=s.plan.offsets["D"])
        self.assertTrue(np.shares_memory(a, d))
        self.assertEqual(live_peak(s.intervals), 3 * 1024)

    def test_optimizer(self):
        g, f, ref = model()
        s = InferenceSession(g)
        self.assertLess(len(s.graph.nodes), len(g.nodes))
        self.assertNotIn("duplicate", [n.output for n in s.graph.nodes])
        self.assertNotIn("dead", [n.output for n in s.graph.nodes])
        self.assertNotIn("scale", [n.output for n in s.graph.nodes])
        h = Graph({"x": TensorType((2,))}, {"c": np.ones(2, np.float32)},
                  [Node("Add", ("x", "c"), "a"), Node("Relu", ("a",), "y")], ("y",))
        self.assertEqual(InferenceSession(h).graph.nodes[0].op, "AddRelu")

    def test_arena(self):
        a = Arena(256)
        t = TensorType((16,))
        x = a.allocate("x", t)
        y = a.allocate("y", t)
        self.assertEqual(x.ctypes.data % 64, 0)
        self.assertFalse(np.shares_memory(x, y))
        ptr = x.ctypes.data
        del x
        a.free("x")
        z = a.allocate("z", t)
        self.assertEqual(z.ctypes.data, ptr)
        del z, y
        a.free("z")
        a.free("y")
        self.assertEqual(len(a.blocks), 1)
        self.assertEqual(a.blocks[0].size, 256)
        with self.assertRaises(KeyError):
            a.free("y")

    def test_validation(self):
        with self.assertRaises(ValueError):
            Graph({}, {}, [Node("Relu", ("b",), "a"), Node("Relu", ("a",), "b")], ("a",)).ordered()
        with self.assertRaises(ValueError):
            Graph({}, {}, [Node("Relu", ("missing",), "a")], ("a",)).ordered()
        g, f, _ = model()
        with self.assertRaises(ValueError):
            InferenceSession(g).run({"x": f["x"].astype(np.float64)})

    def test_shape_and_critical_path(self):
        g = Graph({"x": TensorType((2, 3))}, {}, [
            Node("Transpose", ("x",), "a", {"perm": [1, 0]}),
            Node("Reshape", ("a",), "b", {"shape": [6]}),
            Node("Concat", ("b", "b"), "c", {"axis": 0}),
            Node("ReduceMean", ("c",), "y", {"axis": 0, "keepdims": False}),
        ], ("y",))
        self.assertEqual(infer_types(g)["y"].shape, ())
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
