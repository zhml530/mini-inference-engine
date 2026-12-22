"""Load any ONNX model with this engine, run it, and optionally check it against a reference.

Examples (from the repository root):

    python -m examples.run_onnx --model resnet50.onnx
    python -m examples.run_onnx --model yolo.onnx --shape images=1,3,640,640 --compare
    python -m examples.run_onnx --model seg.onnx --input input.npy --trace trace.json

``--compare`` uses onnxruntime when it is installed, otherwise the (slow) ONNX
reference evaluator. Only the comparison uses another runtime; the engine
always executes the model with its own NumPy kernels.
"""
import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from mini_engine import InferenceSession
from mini_engine.frontend import load_onnx


def parse_shape(text):
    name, _, dims = text.partition("=")
    if not dims:
        raise argparse.ArgumentTypeError("expected NAME=D0,D1,...")
    return name, tuple(int(d) for d in dims.split(","))


def reference_outputs(model_path, feeds):
    try:
        import onnxruntime as ort
        session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        names = [o.name for o in session.get_outputs()]
        return "onnxruntime", dict(zip(names, session.run(names, feeds)))
    except ImportError:
        import onnx
        from onnx.reference import ReferenceEvaluator
        model = onnx.load(str(model_path))
        evaluator = ReferenceEvaluator(model)
        names = [o.name for o in model.graph.output]
        return "onnx.reference", dict(zip(names, evaluator.run(None, feeds)))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--shape", type=parse_shape, action="append", default=[],
                        help="Fix an input shape, e.g. input=1,3,224,224 (repeatable)")
    parser.add_argument("--input", type=Path, help=".npy file for a single-input model (default: random)")
    parser.add_argument("--runs", type=int, default=3, help="Timed runs after one warmup run")
    parser.add_argument("--compare", action="store_true", help="Compare outputs with a reference runtime")
    parser.add_argument("--no-optimize", action="store_true", help="Skip graph optimization passes")
    parser.add_argument("--trace", type=Path, help="Write a Chrome trace of the last run")
    args = parser.parse_args()

    start = perf_counter()
    try:
        graph = load_onnx(args.model, input_shapes=dict(args.shape))
    except (NotImplementedError, ValueError) as error:
        parser.exit(1, f"Import failed: {error}\n")
    import_s = perf_counter() - start
    session = InferenceSession(graph, optimize=not args.no_optimize)
    compile_s = perf_counter() - start - import_s

    rng = np.random.default_rng(0)
    feeds = {}
    for name, tensor_type in graph.inputs.items():
        if args.input is not None:
            feeds[name] = np.load(args.input).astype(np.float32).reshape(tensor_type.shape)
        else:
            feeds[name] = rng.random(tensor_type.shape, dtype=np.float32)

    session.run(feeds)  # warmup
    times = []
    for _ in range(max(1, args.runs)):
        start = perf_counter()
        outputs = session.run(feeds)
        times.append(perf_counter() - start)

    ops = Counter(n.op for n in session.graph.nodes)
    weights = sum(v.nbytes for v in session.graph.constants.values())
    print(f"Model: {args.model.name}")
    print(f"Inputs: {', '.join(f'{k}{t.shape}' for k, t in graph.inputs.items())}")
    print(f"Import {import_s:.2f}s, compile {compile_s:.2f}s, "
          f"run median {np.median(times) * 1e3:.1f} ms over {len(times)} runs")
    print(f"Nodes: {len(graph.nodes)} imported -> {len(session.graph.nodes)} optimized; "
          f"weights {weights / 1e6:.1f} MB; activation arena {session.plan.capacity / 1e6:.1f} MB")
    print("Ops:", ", ".join(f"{op}x{n}" for op, n in ops.most_common()))
    for name, value in outputs.items():
        print(f"Output {name}: shape={value.shape} mean={value.mean():.5g} std={value.std():.5g}")

    if args.compare:
        runtime, expected = reference_outputs(args.model, feeds)
        worst = 0.0
        for name, value in outputs.items():
            ref = expected[name]
            diff = np.abs(value - ref).max()
            scale = max(np.abs(ref).max(), 1e-6)
            worst = max(worst, diff / scale)
            line = f"vs {runtime} {name}: max|diff|={diff:.3g} (relative {diff / scale:.3g})"
            if value.ndim == 2 and value.shape[1] > 1:
                line += f", top-1 agreement {np.mean(value.argmax(1) == ref.argmax(1)):.0%}"
            print(line)
        print("MATCH" if worst < 1e-3 else "MISMATCH")
    if args.trace:
        session.profiler.export_trace(args.trace)


if __name__ == "__main__":
    main()
