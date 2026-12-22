import unittest

import numpy as np

from examples.models import memory_model
from mini_engine import InferenceSession, TensorType
from mini_engine.memory import Arena, live_peak


class TestMemory(unittest.TestCase):
    def test_liveness_and_static_plan(self):
        graph, feeds, _ = memory_model()
        s = InferenceSession(graph, optimize=False)
        self.assertEqual([(x.name, x.begin, x.end) for x in s.intervals],
                         [("A", 0, 2), ("B", 1, 3), ("C", 2, 3), ("D", 3, 4), ("Y", 4, 5)])
        self.assertEqual(s.plan.offsets["A"], s.plan.offsets["D"])
        self.assertEqual(s.plan.capacity, 3 * 1024)
        s.plan.validate()
        s.run(feeds)
        a = np.ndarray((256,), np.float32, buffer=s.static_region, offset=s.plan.offsets["A"])
        d = np.ndarray((256,), np.float32, buffer=s.static_region, offset=s.plan.offsets["D"])
        self.assertTrue(np.shares_memory(a, d))
        self.assertEqual(live_peak(s.intervals), 3 * 1024)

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


if __name__ == "__main__":
    unittest.main()
