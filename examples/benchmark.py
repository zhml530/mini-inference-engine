import argparse
from time import perf_counter_ns

import numpy as np

from examples.models import model
from mini_engine import InferenceSession


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--width", type=int, default=128)
    args = p.parse_args()
    if min(args.runs, args.batch, args.width) < 1 or args.warmup < 0:
        p.error("positive runs/batch/width and nonnegative warmup required")
    graph, feeds, ref = model(args.batch, args.width)
    print("Measurements include runtime and profiling overhead; NOT backend-only timings.")
    for optimize, strategy, exec_mode in [
        (False, "naive", "sequential"), (True, "naive", "sequential"),
        (True, "dynamic_arena", "sequential"), (True, "static_plan", "sequential"),
        (True, "naive", "parallel")
    ]:
        start = perf_counter_ns()
        s = InferenceSession(graph, optimize=optimize, memory_strategy=strategy, executor=exec_mode)
        setup = (perf_counter_ns() - start)/1e6
        for _ in range(args.warmup):
            s.run(feeds)
        times, backing = [], []
        for _ in range(args.runs):
            start = perf_counter_ns()
            result = s.run(feeds)
            times.append((perf_counter_ns()-start)/1e6)
            backing.append(s.metrics["backing_allocations"])
        np.testing.assert_allclose(result["y"], ref, rtol=1e-5, atol=1e-6)
        p50, p95, p99 = np.percentile(times, [50, 95, 99])
        print(f"opt={optimize} {strategy:14} {exec_mode:10} "
              f"setup={setup:.3f}ms p50/p95/p99={p50:.3f}/{p95:.3f}/{p99:.3f}ms "
              f"peak={s.metrics['logical_peak_bytes']}B reserved={s.metrics['reserved_bytes']}B "
              f"backing allocs during measured runs={sum(backing)}")


if __name__ == "__main__":
    main()
