"""InferenceSession: compile a graph once, then run it many times on the CPU.

Compile (``__init__``): optimize -> topological order -> shape inference ->
liveness -> static memory plan. Run: bind feeds, execute kernels sequentially or
in parallel, copy the outputs out of the engine-owned buffers.
"""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from copy import deepcopy
from threading import Lock
from time import perf_counter_ns

import numpy as np

from ..analysis import critical_path
from ..ir import infer_types
from ..kernels import KernelRegistry
from ..memory import Arena, aligned_region, live_peak, liveness, plan_memory
from ..passes import PassManager
from .profiler import Profiler
from .report import print_table

MEMORY_STRATEGIES = {"naive", "dynamic_arena", "static_plan"}
EXECUTORS = {"sequential", "parallel"}


class InferenceSession:
    """One synchronous invocation at a time per session; float32 static shapes."""
    def __init__(self, graph, *, optimize=True, memory_strategy="static_plan",
                 executor="sequential", workers=2, arena_initial=4096, backend="numpy"):
        if backend != "numpy":
            raise NotImplementedError("This edition implements CPU/NumPy only")
        if memory_strategy not in MEMORY_STRATEGIES:
            raise ValueError("Invalid memory strategy")
        if executor not in EXECUTORS or workers < 1:
            raise ValueError("Invalid executor configuration")
        if executor == "parallel" and memory_strategy != "naive":
            raise ValueError("Parallel uses independent allocations; serial liveness is unsafe")
        self.original = deepcopy(graph)
        self.graph, self.pass_report = PassManager().run(graph) if optimize else (deepcopy(graph), [])
        self.order = self.graph.ordered()
        self.types = infer_types(self.graph)
        self.intervals = liveness(self.graph, self.types)
        self.plan = plan_memory(self.intervals)
        self.placement = {n.output: "CPU" for n in self.order}
        self.strategy, self.executor, self.workers = memory_strategy, executor, workers
        self.arena = Arena(arena_initial)
        self.static_region = None
        self.registry = KernelRegistry()
        self.lock = Lock()
        self.profiler = Profiler()
        self.metrics = {}

    # ---------------------------------------------------------------- running
    def run(self, feeds):
        # Synchronous session lock prevents concurrent runs from sharing writable memory.
        with self.lock:
            values = self._bind_feeds(feeds)
            self.profiler = Profiler()
            start = perf_counter_ns()
            try:
                if self.executor == "parallel":
                    self._run_parallel(values)
                else:
                    self._run_sequential(values)
                # Outputs escape the arena; copies remain valid across subsequent runs.
                result = {x: values[x].copy() for x in self.graph.outputs}
                self.metrics["output_copy_bytes"] = sum(v.nbytes for v in result.values())
                return result
            finally:
                if self.strategy == "dynamic_arena":
                    for x in list(self.arena.active):
                        self.arena.free(x)
                    self.metrics.update(self.arena.snapshot())
                self.profiler.elapsed_ms = (perf_counter_ns() - start) / 1e6

    def _bind_feeds(self, feeds):
        if set(feeds) != set(self.graph.inputs):
            raise ValueError("Feeds must match graph inputs")
        values = dict(self.graph.constants)
        for x, t in self.graph.inputs.items():
            v = feeds[x]
            if not isinstance(v, np.ndarray) or v.dtype != np.float32 or v.shape != t.shape:
                raise ValueError(f"{x}: expected float32 {t.shape}")
            values[x] = v
        return values

    def _execute(self, node, inputs, out):
        start = perf_counter_ns()
        self.registry.execute(node, inputs, out)
        self.profiler.record(node, start, perf_counter_ns())

    def _allocate_output(self, node):
        t = self.types[node.output]
        if self.strategy == "naive":
            return np.empty(t.shape, np.float32)
        if self.strategy == "dynamic_arena":
            return self.arena.allocate(node.output, t)
        return np.ndarray(t.shape, np.float32, buffer=self.static_region,
                          offset=self.plan.offsets[node.output])

    def _run_sequential(self, values):
        self.metrics = {}
        self.arena.stats.clear()
        logical, peak, fresh = 0, 0, 0
        if self.strategy == "static_plan" and self.static_region is None:
            self.static_region = aligned_region(self.plan.capacity)
            fresh = int(self.plan.capacity > 0)
        retire = {}  # step -> values whose last use is that step
        for x in self.intervals:
            retire.setdefault(x.end, []).append(x.name)
        for i, node in enumerate(self.order):
            out = self._allocate_output(node)
            if self.strategy == "naive":
                fresh += 1
            values[node.output] = out
            logical += self.types[node.output].nbytes
            peak = max(peak, logical)
            self.profiler.memory.append({"step": i, "value": node.output, "live_bytes": logical})
            self._execute(node, [values[e.value] for e in self.graph.in_edges(node)], out)
            # Drop references only after kernel completion; CPU calls are synchronous.
            for x in retire.get(i, []):
                values.pop(x)
                logical -= self.types[x].nbytes
                if self.strategy == "dynamic_arena":
                    self.arena.free(x)
            del out
        self.metrics.update(logical_peak_bytes=peak,
                            tensor_allocations=len(self.order),
                            backing_allocations=fresh,
                            reserved_bytes=self.plan.capacity if self.strategy == "static_plan" else 0,
                            planned_capacity_bytes=self.plan.capacity,
                            persistent_weight_bytes=self._weight_bytes())

    def _run_parallel(self, values):
        """Ready-queue scheduling driven by in/out edges. Keeps every value until the end."""
        graph = self.graph
        pending = {n: sum(e.src is not None for e in graph.in_edges(n)) for n in self.order}
        ready = [n for n in self.order if pending[n] == 0]
        running = {}
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            while ready or running:
                while ready and len(running) < self.workers:
                    node = ready.pop(0)
                    out = np.empty(self.types[node.output].shape, np.float32)
                    inputs = [values[e.value] for e in graph.in_edges(node)]
                    running[pool.submit(self._execute, node, inputs, out)] = (node, out)
                done, _ = wait(running, return_when=FIRST_COMPLETED)
                for future in done:
                    node, out = running.pop(future)
                    future.result()
                    values[node.output] = out
                    for edge in graph.out_edges(node):
                        pending[edge.dst] -= 1
                        if pending[edge.dst] == 0:
                            ready.append(edge.dst)
        self.metrics = {"logical_peak_bytes": sum(x.size for x in self.intervals),
                        "tensor_allocations": len(self.order), "backing_allocations": len(self.order),
                        "reserved_bytes": 0, "planned_capacity_bytes": None,
                        "persistent_weight_bytes": self._weight_bytes()}

    def _weight_bytes(self):
        return sum(v.nbytes for v in self.graph.constants.values())

    # -------------------------------------------------------------- reporting
    def print_memory_plan(self):
        print("Memory plan (serial)")
        print_table(("Value", "Begin", "End", "Bytes", "Offset (B)"),
                    [(x.name, x.begin, x.end, f"{x.size:,}", f"{self.plan.offsets[x.name]:,}")
                     for x in self.intervals], numeric_columns=(1, 2, 3, 4))
        print(f"Logical serial peak: {live_peak(self.intervals):,} bytes | "
              f"Planned capacity: {self.plan.capacity:,} bytes")
        if self.executor == "parallel":
            print("Serial memory plan is not used by the parallel executor.")

    def execution_plan(self):
        """Lower graph nodes to a simple device/kernel/storage dispatch plan."""
        return [{"index": i, "kernel": n.op, "device": self.placement[n.output],
                 "inputs": n.inputs, "output": n.output,
                 "offset": self.plan.offsets[n.output] if self.strategy == "static_plan" else None}
                for i, n in enumerate(self.order)]

    def print_execution_plan(self):
        print("Execution plan")
        print_table(("Index", "Kernel", "Device", "Inputs", "Output", "Offset (B)"),
                    [(row["index"], row["kernel"], row["device"], ", ".join(row["inputs"]),
                      row["output"], f'{row["offset"]:,}' if row["offset"] is not None else "-")
                     for row in self.execution_plan()], numeric_columns=(0, 5))

    def summary(self):
        costs = {e["value"]: e["duration_us"] for e in self.profiler.events}
        duration, path = critical_path(self.graph, costs)
        return dict(self.metrics, elapsed_ms=self.profiler.elapsed_ms,
                    estimated_critical_path_us=duration, critical_path=path)
