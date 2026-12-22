"""Per-kernel timing events, exportable as a Chrome Trace (chrome://tracing, Perfetto)."""
import json
from threading import Lock, get_ident
from time import perf_counter_ns


class Profiler:
    def __init__(self):
        self.events = []
        self.memory = []
        self.lock = Lock()
        self.origin = perf_counter_ns()
        self.elapsed_ms = 0.0

    def record(self, node, start, end):
        with self.lock:
            self.events.append({"name": node.op, "value": node.output,
                                "start_us": (start - self.origin) / 1000,
                                "duration_us": (end - start) / 1000,
                                "thread": get_ident()})

    def export_trace(self, path):
        trace = [{"name": e["name"] + " " + e["value"], "cat": "kernel", "ph": "X",
                  "pid": 1, "tid": e["thread"], "ts": e["start_us"], "dur": e["duration_us"]}
                 for e in self.events]
        with open(path, "w", encoding="utf8") as f:
            json.dump({"traceEvents": trace}, f, indent=2)
