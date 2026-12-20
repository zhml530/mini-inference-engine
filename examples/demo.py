import json
from pathlib import Path

import numpy as np

from examples.models import memory_model, model
from mini_engine import InferenceSession


def main():
    graph, feeds, ref = model()
    original = InferenceSession(graph, optimize=False)
    np.testing.assert_allclose(original.run(feeds)["y"], ref, rtol=1e-5, atol=1e-6)
    session = InferenceSession(graph)
    np.testing.assert_allclose(session.run(feeds)["y"], ref, rtol=1e-5, atol=1e-6)
    print("Pass report (name, before, after):")
    for p in session.pass_report:
        print(p)
    print("Optimized graph:")
    print(session.graph.mermaid())
    print("Memory plan:")
    session.print_memory_plan()
    print(json.dumps(session.summary(), indent=2))
    g, f, ref = memory_model()
    print("\nMemory reuse example:")
    for strategy in ("naive", "dynamic_arena", "static_plan"):
        engine = InferenceSession(g, optimize=False, memory_strategy=strategy)
        np.testing.assert_allclose(engine.run(f)["Y"], ref, rtol=1e-5, atol=1e-6)
        print(strategy, engine.summary())
        if strategy == "static_plan":
            engine.print_memory_plan()
    out = Path("artifacts")
    out.mkdir(exist_ok=True)
    session.profiler.export_trace(out / "trace.json")
    (out / "graph-before.mmd").write_text(graph.mermaid(), encoding="utf8")
    (out / "graph-after.mmd").write_text(session.graph.mermaid(), encoding="utf8")
    (out / "memory.json").write_text(json.dumps(session.profiler.memory, indent=2), encoding="utf8")
    print("All outputs match independent references.")


if __name__ == "__main__":
    main()
