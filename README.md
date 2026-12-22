# Mini Inference Engine — Fundamentals Lab

[![CI](https://github.com/zhml530/mini-inference-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/zhml530/mini-inference-engine/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

English | [简体中文](README-cn.md)

A teaching-oriented Python inference engine for engineers familiar with C++, ONNX Runtime, and CUDA. It demonstrates real graph optimization, tensor buffer reuse, and execution mechanisms rather than replacing production inference frameworks. NumPy is the computation backend; the engine handles graph scheduling and arena management.

**Highlights**

- **Graph IR + compiler passes** — SSA graph with explicit in/out edges, validation, topological sort, shape inference, constant folding, CSE, DCE, and Add→Relu fusion.
- **Three memory strategies** — naive allocation, a dynamic best-fit arena with split/coalesce, and an ahead-of-time static offset planner built on live-interval analysis.
- **Sequential and parallel executors** with a profiler that exports Chrome Trace timelines.
- **ONNX importer for common CNN models** — a deliberately small set of about 20 operators (grouped/depthwise Conv, BatchNorm, pooling, Resize, Gemm, ...), import-time folding of shape subgraphs, and opsets 7–21. SqueezeNet, DenseNet, MobileNetV2, ShuffleNetV2, and EfficientNet run on the engine's own NumPy kernels and match ONNX Runtime. See [docs/ONNX-Ops.md](docs/ONNX-Ops.md).
- Small and readable: about 1,200 lines of core code, built for reading and modifying.

## 1. Quick Start

Requires Python 3.10+. No GPU or ONNX Runtime is needed. The MNIST model and test images are included in this repository, so no model or image downloads are required to run the examples. Install all Python dependencies (NumPy, ONNX, and Pillow) using requirements.txt.

### 1.1 Dependencies and Basic Examples

Windows (PowerShell):

```powershell
git clone https://github.com/zhml530/mini-inference-engine.git
cd mini-inference-engine
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m examples.demo
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m examples.benchmark --runs 100 --warmup 10
```

Linux / macOS:

```bash
git clone https://github.com/zhml530/mini-inference-engine.git
cd mini-inference-engine
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m examples.demo
python -m unittest discover -s tests -v
python -m examples.benchmark --runs 100 --warmup 10
```

Run the examples as modules from the repository root, not as scripts from the examples directory. The remaining commands in this README use Windows paths; on Linux/macOS, replace `.\.venv\Scripts\python.exe` with `python` and `\` with `/`.

### 1.2 Local ONNX Example

The ONNX examples need no additional dependencies beyond requirements.txt. Run a small, locally generated model:

```powershell
.\.venv\Scripts\python.exe -m examples.onnx_demo
```

examples.onnx_demo generates a small ONNX model and runs it using this engine. No external model download is required.

### 1.3 Real MNIST Image Inference

Run the approximately 26 KB [MNIST-12 ONNX model](https://huggingface.co/onnxmodelzoo/mnist-12) using this engine's NumPy kernels, including Conv, MaxPool, and MatMul. Execution does not use ONNX Runtime.

The repository includes models\mnist-12.onnx and ten real MNIST test images, models\mnist-test\digit-0.png through digit-9.png. After installing the dependencies, run inference directly from the repository root:

```powershell
.\.venv\Scripts\python.exe -m examples.mnist_classify --image models\mnist-test\digit-7.png
```

No network access is needed for inference. To regenerate the included test images, optionally run `python -m examples.prepare_mnist_inputs` using an environment with the dependencies installed. This preparation script downloads the MNIST test set and selects one image per digit; it requires internet access when the dataset is not cached.

| Parameter | Description |
|---|---|
| `--image` | Required image path; accepts PNG, JPEG, and other formats readable by Pillow |
| `--model` | Optional ONNX model path; defaults to models\mnist-12.onnx in the repository |
| `--trace` | Optional trace output path; defaults to trace.json in the current directory |

```powershell
.\.venv\Scripts\python.exe -m examples.mnist_classify --image models\mnist-test\digit-3.png --model models\mnist-12.onnx --trace mnist-trace.json
```

The input should contain a single handwritten digit in **white on a black background**. The example converts it to grayscale, resizes it to 28x28, and divides by 255 to produce a float32 [1,1,28,28] input in [0,1]. It does not automatically invert, crop, or center the image. An alternative --model must still be a single-input MNIST model compatible with this input shape.

Output includes `Predicted digit: 7` (for digit-7.png), raw scores for the ten classes, the execution plan, memory plan, and performance statistics. Raw scores are not probabilities. Import the trace file into a timeline viewer supporting Chrome Trace format. Create any custom output directory in advance.

### 1.4 Run Your Own ONNX Model

`examples.run_onnx` loads any ONNX model, runs it on random (or `.npy`) input, and prints timing, the optimized operator mix, and output statistics. `--compare` checks every output against ONNX Runtime when it is installed, otherwise against the slower ONNX reference evaluator.

```powershell
.\.venv\Scripts\python.exe -m examples.run_onnx --model resnet50-v1-12.onnx --compare
.\.venv\Scripts\python.exe -m examples.run_onnx --model yolo.onnx --shape images=1,3,640,640
```

Shapes must be static. A dynamic batch dimension defaults to 1; fix any other dynamic dimension with `--shape NAME=D0,D1,...` (or `load_onnx(path, input_shapes={...})` in Python). If a model uses an unsupported operator, the import error names the operator and the node. [docs/ONNX-Ops.md](docs/ONNX-Ops.md) lists what is supported and which models have been verified.

## 2. Architecture

```mermaid
flowchart TD
    A[Graph IR / ONNX Importer] --> B[Validate and Topological Sort]
    B --> C[Shape Inference]
    C --> D[Pass Manager: Fold CSE DCE Fusion]
    D --> E[CPU Device Placement and Execution Plan]
    E --> F[Live Interval Analysis]
    F --> G[Static Offset Planner]
    E --> H[Sequential or Parallel Executor]
    G --> H
    H --> I[NumPy Kernel Registry]
    H --> J[Naive / Dynamic Arena / Static Arena]
    H --> K[Profiler / Trace]
```

## 3. Learning Path (Try One Code Change per Stage)

| Stage | Files to Read | Exercise |
|---|---|---|
| 1. Graph IR | ir/graph.py, ir/tensor.py, examples/models.py | Print `in_edges`/`out_edges` of every node, reorder node definitions, introduce an invalid cycle, and check validation |
| 2. Shape Inference | ir/shape_inference.py | Add a shape rule for a new operator and check it on a small graph |
| 3. Graph Optimization | passes/*.py, analysis/cost.py | Add an Identity elimination pass using `replace_all_uses` + `remove_node`; reorder passes; add fusion counterexamples with multiple consumers |
| 4. Kernels | kernels/*.py | Implement and register the kernel for the operator from stage 2 |
| 5. Memory | memory/liveness.py, memory/static_planner.py, memory/arena.py | Calculate live intervals and offsets manually, compare actual pointers, and try a best-fit static planner |
| 6. Runtime | runtime/session.py, runtime/profiler.py | Change ready-queue priorities, measure parallel overhead, and inspect profiler traces |
| 7. Import | frontend/onnx_importer.py, examples/onnx_demo.py, examples/mnist_classify.py | Start with a small ONNX graph, then run the real MNIST CNN and observe Conv/MaxPool and memory reuse |
| 8. GPU Extension | [docs/GPU-Extension.md](docs/GPU-Extension.md) (Chinese) | Extend the allocator, kernel, and completion abstractions to CUDA |

### Graph edges in one minute

Every value is defined once (SSA). An `Edge(src, dst, value, slot)` means "`value` flows from node `src` into input slot `slot` of node `dst`"; `src` is `None` for graph inputs and constants.

```python
from examples.models import memory_model

graph, _, _ = memory_model()
a = graph.producer("A")
graph.out_edges(a)              # A -> B (slot 0), A -> C (slot 0)
graph.in_edges(graph.producer("D"))  # B -> D (slot 0), C -> D (slot 1)
graph.successors(a), graph.predecessors(a)
```

Topological sort, DCE, fusion legality checks, liveness, the parallel scheduler, and the critical-path analysis all walk these edges. Passes change the graph only through `add_node`, `remove_node`, `replace_node`, `set_input`, and `replace_all_uses`, which keep both edge directions in sync.

## 4. API Example

```python
from mini_engine import InferenceSession
from examples.models import model

graph, feeds, reference = model()
s = InferenceSession(graph, optimize=True, memory_strategy="static_plan")
result = s.run(feeds)
s.print_execution_plan()
s.print_memory_plan()
print(s.summary())
s.profiler.export_trace("trace.json")
```

examples.demo generates graph-before.mmd, graph-after.mmd, trace.json, and memory.json in artifacts. Paste the .mmd contents into a wiki supporting Mermaid; import trace.json into a timeline viewer supporting Chrome Trace format.

## 5. Core Experiment: Real Memory Reuse

examples.models.memory_model builds the following graph, where each intermediate value occupies 1024 bytes:

```mermaid
flowchart LR
    X --> A[Relu A]
    A --> B[Sigmoid B]
    A --> C[Identity C]
    B --> D[Add D]
    C --> D
    D --> Y[Relu Y]
```

With optimization disabled, execute nodes in the order A, B, C, D, Y:

| Value | Definition | Last use | Offset |
|---|---:|---:|---:|
| A | 0 | 2 | 0 |
| B | 1 | 3 | 1024 |
| C | 2 | 3 | 2048 |
| D | 3 | 4 | 0 |
| Y | 4 | 5 | 1024 |

Live intervals are inclusive: a running operator's inputs and output are simultaneously live. Therefore, A/D can share offset 0, B/Y can share offset 1024, and C has a separate interval. Y remains live until its caller-owned copy has been created. The total planned capacity is 3072 bytes, compared with 5120 bytes if every result is retained separately. These figures exclude inputs, weights, external output copies, and temporary workspace.

Compare three strategies: Naive allocates each tensor independently and releases it promptly; Dynamic Arena splits and coalesces free chunks on demand at runtime; Static Plan calculates offsets during initialization and creates NumPy views over the same preallocated buffer for each run. Verify actual memory addresses and sharing using ndarray.ctypes.data and np.shares_memory.

The three strategies may have identical logical live peaks; static planning does not necessarily reduce logical tensor storage. Differences lie in backing allocations, capacity, fragmentation, allocation searches, and caching. After warmup, Dynamic Arena may retain more memory while avoiding frequent backing allocations. Python free-list maintenance can make it slower than direct NumPy allocation; this is a normal and useful observation.

## 6. Metric Definitions

| Field | Meaning |
|---|---|
| logical_peak_bytes | Peak logical bytes of live intermediate tensors during execution, including internal output tensors |
| reserved_bytes | Backing-region capacity currently retained by the arena; zero for naive allocation, which has no arena |
| planned_capacity_bytes | Size of the static sequential memory plan; not used in parallel mode |
| backing_allocations | Number of backing allocations during this run, excluding external output copies |
| output_copy_bytes | Bytes copied into independent outputs returned to the caller |
| persistent_weight_bytes | Bytes occupied by constants after optimization |
| peak_in_use | Peak aligned storage occupied by live Dynamic Arena chunks during this run |
| free_list_hits | Number of allocations served from existing free chunks; not necessarily the number of cross-tensor reuses |
| estimated_critical_path_us | Estimated lower bound along DAG dependency paths using measured kernel durations, excluding scheduling and additional resource constraints |

These metrics are not process RSS. They exclude NumPy/BLAS internal workspace, Python objects, extra backing bytes for alignment, inputs, and interpreter overhead. Do not draw production-performance conclusions from only 20 benchmark runs.

## 7. Scope and Non-Goals

- CPU backend: static shapes, float32, and pure single-output operators. Convolution, pooling, and Resize are 2-D NCHW. Layout operators (Reshape, Transpose, Slice, ...) always copy into planned outputs rather than introducing complex aliasing. See [docs/ONNX-Ops.md](docs/ONNX-Ops.md) for the operator list.
- Fusion is a graph-level AddRelu rewrite: two NumPy ufuncs write to the same output. It is not a native fused kernel.
- The parallel executor uses ThreadPoolExecutor and dependency counts. It only supports naive allocation and retains all outputs until execution finishes, avoiding unsafe application of sequential liveness. The GIL and internal BLAS threads may reduce performance.
- Device placement is explicitly CPU-only. IR lowering produces an interpreter dispatch plan, not machine code. analysis/cost.py is an illustrative analysis model and does not automatically drive the optimizer.
- Dynamic shapes, multi-output operators (other than Split, which is lowered), control flow, stateful operators, GPU backends, training, quantization, and the full ONNX specification are not supported. The importer covers opsets 7–21 for the listed operators and rejects unsupported attributes or forms with an error that names the node. This is not production-grade.
- Runs within the same session are serialized by a lock. Returned results are independent of reused buffers. Do not expose arena views externally or modify inputs during a run.

## 8. Validation

The core CPU modules have passed validation on Windows with Python 3.11 and NumPy 2.4.6. Tests cover all three memory strategies, graph optimization and validation, shape inference, parallel scheduling, actual address reuse, arena splitting and coalescing, and output persistence. After installing requirements.txt, the ONNX tests compare every supported operator (about 40 single-node cases across opsets) with the ONNX reference evaluator, check shape-subgraph folding, and classify all ten bundled MNIST digits. Real ONNX Model Zoo models are checked against ONNX Runtime with `examples.run_onnx --compare`; see [docs/ONNX-Ops.md](docs/ONNX-Ops.md).

## 9. Project Layout

Packages follow the path a model takes through the engine:

```text
mini_engine/
  ir/                  1. Graph IR
    tensor.py            TensorType (static float32 shape)
    graph.py             Node, Edge, Graph: in/out edges, validation, topological order, mutation API
    shape_inference.py   Per-operator shape rules + whole-graph propagation
    visualize.py         Mermaid rendering
  frontend/            Model importers
    onnx_importer.py     ONNX subset importer (requires the onnx package)
  passes/              2. Graph optimization
    constant_folding.py  fold_batchnorm.py  cse.py  dce.py  fusion.py
    pass_manager.py      Runs the pipeline and verifies the graph after every pass
  kernels/             3. Operator implementations (NumPy)
    registry.py          Op name -> kernel dispatch
    elementwise.py       Add/Sub/Mul/Div, Relu, Clip, Sigmoid
    tensor_ops.py        MatMul/Gemm, layout, ReduceMean, Softmax
    nn.py                Conv, pooling, BatchNorm, Resize
  memory/              4. Memory management
    liveness.py          Live intervals from out-edges
    static_planner.py    Ahead-of-time offset planner
    arena.py             Dynamic best-fit arena (split / coalesce)
    alignment.py         64-byte alignment helpers
  runtime/             5. Execution
    session.py           InferenceSession, sequential and parallel executors
    profiler.py          Kernel timing + Chrome Trace export
    report.py            Plan tables
  analysis/            6. Analysis
    cost.py              Illustrative roofline-style cost model
    critical_path.py     Longest dependency chain
examples/              demo, benchmark, ONNX demo, MNIST classifier, run_onnx (any ONNX model), MNIST input preparation
models/                mnist-12.onnx and ten MNIST test digits
tests/                 One test module per package (runs under pytest too)
docs/                  ONNX operator support, GPU extension design exercise
```

Dependencies point one way: `ir` ← `kernels` ← `passes`, `memory` ← `runtime`; `frontend` and `analysis` depend only on `ir`.

## 10. Contributing

Issues and pull requests are welcome. Before opening a PR:

```bash
pip install -e ".[dev]"
ruff check .
python -m unittest discover -s tests -v
```

Keep changes small and readable: this is a teaching codebase, so clarity beats completeness. New operators need a shape rule in `mini_engine/ir/shape_inference.py`, a kernel registered in `mini_engine/kernels/registry.py`, and a test against an independent reference (NumPy or the ONNX reference evaluator).

## 11. Acknowledgements

The bundled `models/mnist-12.onnx` comes from the [ONNX Model Zoo](https://github.com/onnx/models) (MNIST-12), and the test digits are taken from the [MNIST](http://yann.lecun.com/exdb/mnist/) test set.

## License

[MIT](LICENSE). The bundled MNIST model and images keep their original licenses.
