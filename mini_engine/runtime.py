"""CPU execution, profiling, scheduling and device placement."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from copy import deepcopy
from threading import Lock
from time import perf_counter_ns
import json
import numpy as np
from .ir import infer_types
from .optimizer import PassManager
from .memory import Arena, liveness, live_peak, plan_memory, aligned_region
from .kernels import KernelRegistry


def _print_table(headers, rows, numeric_columns=()):
    rows = [[str(value) for value in row] for row in rows]
    widths = [max([len(header)] + [len(row[i]) for row in rows])
              for i, header in enumerate(headers)]

    def format_row(row):
        return " | ".join(value.rjust(width) if i in numeric_columns else value.ljust(width)
                          for i, (value, width) in enumerate(zip(row, widths)))

    print(format_row(headers))
    print("-+-".join("-" * width for width in widths))
    for row in rows:
        print(format_row(row))


def critical_path(graph, costs):
    """Longest dependency path with node weights; ignores resource constraints."""
    by_value, paths = {}, {}
    for n in graph.ordered():
        prev = max((x for x in n.inputs if x in by_value), key=by_value.get, default=None)
        by_value[n.output] = costs.get(n.output, 0) + by_value.get(prev, 0)
        paths[n.output] = paths.get(prev, []) + [n.output]
    end = max(by_value, key=by_value.get, default=None)
    return by_value.get(end, 0), paths.get(end, [])


class Profiler:
    def __init__(self):
        self.events = []
        self.memory = []
        self.lock = Lock()
        self.origin = perf_counter_ns()
        self.elapsed_ms = 0.0

    def record(self, n, start, end):
        import threading
        with self.lock:
            self.events.append({"name": n.op, "value": n.output,
                                "start_us": (start-self.origin)/1000,
                                "duration_us": (end-start)/1000,
                                "thread": threading.get_ident()})

    def export_trace(self, path):
        trace = [{"name": e["name"]+" "+e["value"], "cat": "kernel", "ph": "X",
                  "pid": 1, "tid": e["thread"], "ts": e["start_us"], "dur": e["duration_us"]}
                 for e in self.events]
        with open(path, "w", encoding="utf8") as f:
            json.dump({"traceEvents": trace}, f, indent=2)


class InferenceSession:
    """One synchronous invocation at a time per session; float32 static shapes."""
    def __init__(self, graph, *, optimize=True, memory_strategy="static_plan",
                 executor="sequential", workers=2, arena_initial=4096, backend="numpy"):
        if backend != "numpy":
            raise NotImplementedError("This edition implements CPU/NumPy only")
        if memory_strategy not in {"naive", "dynamic_arena", "static_plan"}:
            raise ValueError("Invalid memory strategy")
        if executor not in {"sequential", "parallel"} or workers < 1:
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

    def _feeds(self, feeds):
        if set(feeds) != set(self.graph.inputs):
            raise ValueError("Feeds must match graph inputs")
        values = dict(self.graph.constants)
        for x, t in self.graph.inputs.items():
            v = feeds[x]
            if not isinstance(v, np.ndarray) or v.dtype != np.float32 or v.shape != t.shape:
                raise ValueError(f"{x}: expected float32 {t.shape}")
            values[x] = v
        return values

    def run(self, feeds):
        # Synchronous session lock prevents concurrent runs from sharing writable memory.
        with self.lock:
            values = self._feeds(feeds)
            self.profiler = Profiler()
            start = perf_counter_ns()
            try:
                if self.executor == "parallel":
                    self._parallel(values)
                else:
                    self._sequential(values)
                # Outputs escape the arena; copies remain valid across subsequent runs.
                result = {x: values[x].copy() for x in self.graph.outputs}
                self.metrics["output_copy_bytes"] = sum(v.nbytes for v in result.values())
                return result
            finally:
                if self.strategy == "dynamic_arena":
                    for x in list(self.arena.active):
                        self.arena.free(x)
                    self.metrics.update(self.arena.snapshot())
                self.profiler.elapsed_ms = (perf_counter_ns() - start)/1e6

    def _execute(self, n, inputs, out):
        start = perf_counter_ns()
        self.registry.execute(n, inputs, out)
        self.profiler.record(n, start, perf_counter_ns())

    def _sequential(self, values):
        self.metrics = {}
        self.arena.stats.clear()
        logical, peak, fresh = 0, 0, 0
        if self.strategy == "static_plan" and self.static_region is None:
            self.static_region = aligned_region(self.plan.capacity)
            fresh = int(self.plan.capacity > 0)
        retire = {}
        for x in self.intervals:
            retire.setdefault(x.end, []).append(x.name)
        for i, n in enumerate(self.order):
            t = self.types[n.output]
            if self.strategy == "naive":
                out = np.empty(t.shape, np.float32)
                fresh += 1
            elif self.strategy == "dynamic_arena":
                out = self.arena.allocate(n.output, t)
            else:
                out = np.ndarray(t.shape, np.float32, buffer=self.static_region,
                                 offset=self.plan.offsets[n.output])
            values[n.output] = out
            logical += t.nbytes
            peak = max(peak, logical)
            self.profiler.memory.append({"step": i, "value": n.output, "live_bytes": logical})
            self._execute(n, [values[x] for x in n.inputs], out)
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
                            persistent_weight_bytes=sum(v.nbytes for v in self.graph.constants.values()))

    def _parallel(self, values):
        """Ready-queue scheduling. Keep produced values until end; no unsafe reuse."""
        producers = {n.output: i for i, n in enumerate(self.order)}
        deps = [{producers[x] for x in n.inputs if x in producers} for n in self.order]
        succ = [[] for _ in deps]
        for i, ds in enumerate(deps):
            for d in ds:
                succ[d].append(i)
        ready = [i for i, ds in enumerate(deps) if not ds]
        pending = [len(ds) for ds in deps]
        running = {}
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            while ready or running:
                while ready and len(running) < self.workers:
                    i = ready.pop(0)
                    n = self.order[i]
                    out = np.empty(self.types[n.output].shape, np.float32)
                    future = pool.submit(self._execute, n, [values[x] for x in n.inputs], out)
                    running[future] = (i, out)
                done, _ = wait(running, return_when=FIRST_COMPLETED)
                for f in done:
                    i, out = running.pop(f)
                    f.result()
                    values[self.order[i].output] = out
                    for j in succ[i]:
                        pending[j] -= 1
                        if pending[j] == 0:
                            ready.append(j)
        self.metrics = {"logical_peak_bytes": sum(x.size for x in self.intervals),
                        "tensor_allocations": len(self.order), "backing_allocations": len(self.order),
                        "reserved_bytes": 0, "planned_capacity_bytes": None,
                        "persistent_weight_bytes": sum(v.nbytes for v in self.graph.constants.values())}

    def print_memory_plan(self):
        print("Memory plan (serial)")
        _print_table(("Value", "Begin", "End", "Bytes", "Offset (B)"),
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
        _print_table(("Index", "Kernel", "Device", "Inputs", "Output", "Offset (B)"),
                     [(row["index"], row["kernel"], row["device"], ", ".join(row["inputs"]),
                       row["output"], f'{row["offset"]:,}' if row["offset"] is not None else "-")
                      for row in self.execution_plan()], numeric_columns=(0, 5))

    def summary(self):
        costs = {e["value"]: e["duration_us"] for e in self.profiler.events}
        duration, path = critical_path(self.graph, costs)
        return dict(self.metrics, elapsed_ms=self.profiler.elapsed_ms,
                    estimated_critical_path_us=duration, critical_path=path)
