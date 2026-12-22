# Mini Inference Engine — 基础实验室

[![CI](https://github.com/zhml530/mini-inference-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/zhml530/mini-inference-engine/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[English](README.md) | 简体中文

一个面向熟悉 C++、ONNX Runtime 和 CUDA 的工程师的教学版 Python 推理引擎。目标是展示真实的图优化、Tensor Buffer 复用与执行机制，而不是替代生产推理框架。NumPy 是计算后端；图调度和 Arena 管理由引擎负责。

导入器有意只保留常见 CNN 模型所需的约 20 个 ONNX 算子（分组/深度卷积、BatchNorm、池化、Resize、Gemm 等），支持 opset 7–21，并在导入时折叠形状计算子图。SqueezeNet、DenseNet、MobileNetV2、ShuffleNetV2、EfficientNet 等模型可直接在引擎自己的 NumPy Kernel 上运行，结果与 ONNX Runtime 一致。

## 1. Windows 快速开始

需要 Python 3.10+，无需 GPU 或 ONNX Runtime。仓库已包含 MNIST 模型和测试图片，运行示例无需下载模型或图片。使用 requirements.txt 统一安装所有 Python 依赖（NumPy、ONNX 和 Pillow）。

### 1.1 安装依赖与基础示例

```powershell
cd mini-inference-engine
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m examples.demo
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m examples.benchmark --runs 100 --warmup 10
```

已有相应依赖时，可以直接运行 python -m 命令。Linux/macOS 使用相应的 Python 环境（.venv/bin/python）。请在仓库根目录使用模块入口运行示例，不要从 examples 目录直接执行脚本。

### 1.2 本地 ONNX 示例

ONNX 示例无需安装 requirements.txt 之外的依赖。运行本地生成的小型模型：

```powershell
.\.venv\Scripts\python.exe -m examples.onnx_demo
```

examples.onnx_demo 生成一个小型 ONNX 模型，并使用本引擎运行，无需下载外部模型。

### 1.3 真实 MNIST 图片推理

使用本引擎的 NumPy Kernel（包括 Conv、MaxPool 和 MatMul）运行约 26 KB 的 [MNIST-12 ONNX 模型](https://huggingface.co/onnxmodelzoo/mnist-12)。执行过程不使用 ONNX Runtime。

仓库已包含 models\mnist-12.onnx 和十张真实 MNIST 测试图片，即 models\mnist-test\digit-0.png 至 digit-9.png。安装依赖后，在仓库根目录直接运行推理：

```powershell
.\.venv\Scripts\python.exe -m examples.mnist_classify --image models\mnist-test\digit-7.png
```

推理无需网络。如需重新生成仓库中的测试图片，可在已安装依赖的环境中运行 `python -m examples.prepare_mnist_inputs`。此准备脚本下载 MNIST 测试集，并为每个数字选取一张图片；数据集未缓存时需要网络。

| 参数 | 说明 |
|---|---|
| `--image` | 必填的图片路径；支持 PNG、JPEG 以及 Pillow 可读取的其他格式 |
| `--model` | 可选的 ONNX 模型路径；默认为仓库中的 models\mnist-12.onnx |
| `--trace` | 可选的 Trace 输出路径；默认为当前目录的 trace.json |

```powershell
.\.venv\Scripts\python.exe -m examples.mnist_classify --image models\mnist-test\digit-3.png --model models\mnist-12.onnx --trace mnist-trace.json
```

输入应包含一个**白字黑底**的手写数字。示例将图片转换为灰度、缩放至 28x28，再除以 255，得到范围为 [0,1] 的 float32 [1,1,28,28] 输入。不会自动反色、裁剪或居中。通过 --model 指定其他模型时，仍需使用兼容此输入形状的单输入 MNIST 模型。

输出包括 `Predicted digit: 7`（对应 digit-7.png）、十个类别的原始分数、执行计划、内存规划和性能统计。原始分数不是概率。Trace 文件可导入支持 Chrome Trace 格式的时间线查看器；自定义输出目录需预先创建。

### 1.4 运行你自己的 ONNX 模型

`examples.run_onnx` 可加载任意 ONNX 模型，用随机输入（或 `.npy` 文件）运行，并打印耗时、优化后的算子分布和输出统计。加上 `--compare` 后，会与 ONNX Runtime（已安装时）逐输出比对，否则退回到较慢的 ONNX reference evaluator。

```powershell
.\.venv\Scripts\python.exe -m examples.run_onnx --model resnet50-v1-12.onnx --compare
.\.venv\Scripts\python.exe -m examples.run_onnx --model yolo.onnx --shape images=1,3,640,640
```

形状必须是静态的。动态的 batch 维默认取 1；其他动态维度需用 `--shape NAME=D0,D1,...`（Python 中为 `load_onnx(path, input_shapes={...})`）指定。遇到不支持的算子时，导入错误会给出算子名和节点名。支持的算子和已验证的模型见 [docs/ONNX-Ops.md](docs/ONNX-Ops.md)。

## 2. 架构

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

## 3. 学习顺序（建议每阶段修改一处代码）

| 阶段 | 阅读文件 | 练习 |
|---|---|---|
| 1. Graph IR | ir/graph.py, ir/tensor.py, examples/models.py | 打印每个节点的 `in_edges`/`out_edges`，改变节点定义顺序，添加非法循环并检查验证结果 |
| 2. 形状推导 | ir/shape_inference.py | 为一个新算子添加形状规则，并在小图上验证 |
| 3. 图优化 | passes/*.py, analysis/cost.py | 用 `replace_all_uses` + `remove_node` 实现 Identity 消除 Pass；调整 Pass 顺序；添加具有多个消费者的 Fusion 反例 |
| 4. Kernel | kernels/*.py | 为阶段 2 的新算子实现并注册 Kernel |
| 5. 内存 | memory/liveness.py, memory/static_planner.py, memory/arena.py | 手算存活区间和偏移量，比较实际指针，并尝试 best-fit 静态规划器 |
| 6. Runtime | runtime/session.py, runtime/profiler.py | 修改就绪队列优先级，测量并行开销，并查看 Profiler Trace |
| 7. 导入 | frontend/onnx_importer.py, examples/onnx_demo.py, examples/mnist_classify.py | 从小型 ONNX 图开始，再运行真实 MNIST CNN，观察 Conv/MaxPool 与内存复用 |
| 8. GPU 扩展 | docs/GPU-Extension.md | 将分配器、Kernel 和完成通知抽象扩展到 CUDA |

### 一分钟了解图的边

每个值只定义一次（SSA）。`Edge(src, dst, value, slot)` 表示"`value` 从节点 `src` 流入节点 `dst` 的第 `slot` 个输入"；对图输入和常量，`src` 为 `None`。

```python
from examples.models import memory_model

graph, _, _ = memory_model()
a = graph.producer("A")
graph.out_edges(a)                   # A -> B (slot 0), A -> C (slot 0)
graph.in_edges(graph.producer("D"))  # B -> D (slot 0), C -> D (slot 1)
graph.successors(a), graph.predecessors(a)
```

拓扑排序、DCE、Fusion 合法性检查、存活分析、并行调度和关键路径分析都基于这些边遍历。Pass 只能通过 `add_node`、`remove_node`、`replace_node`、`set_input`、`replace_all_uses` 修改图，这些方法会同步维护入边和出边。

## 4. API 示例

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

examples.demo 在 artifacts 目录生成 graph-before.mmd、graph-after.mmd、trace.json 和 memory.json。将 .mmd 内容粘贴到支持 Mermaid 的 Wiki；将 trace.json 导入支持 Chrome Trace 格式的时间线查看器。

## 5. 核心实验：真实内存复用

examples.models.memory_model 构建如下图，每个中间值占用 1024 字节：

```mermaid
flowchart LR
    X --> A[Relu A]
    A --> B[Sigmoid B]
    A --> C[Identity C]
    B --> D[Add D]
    C --> D
    D --> Y[Relu Y]
```

关闭优化时，按 A、B、C、D、Y 的顺序执行节点：

| 值 | 定义位置 | 最后使用位置 | 偏移量 |
|---|---:|---:|---:|
| A | 0 | 2 | 0 |
| B | 1 | 3 | 1024 |
| C | 2 | 3 | 2048 |
| D | 3 | 4 | 0 |
| Y | 4 | 5 | 1024 |

存活区间采用闭区间：算子执行时，其输入和输出同时存活。因此 A/D 可以共享偏移量 0，B/Y 可以共享偏移量 1024，C 使用独立区间。Y 保留到调用者拥有的输出副本创建完成。总规划容量为 3072 字节；若分别保留所有结果，则需要 5120 字节。这些数值不包括输入、权重、外部输出副本和临时工作空间。

对比三种策略：Naive 为每个 Tensor 独立分配内存并及时释放；Dynamic Arena 在运行时按需拆分和合并空闲块；Static Plan 在初始化时计算偏移量，每次运行都在同一个预分配 Buffer 上创建 NumPy View。通过 ndarray.ctypes.data 和 np.shares_memory 验证实际内存地址及共享关系。

三种策略的逻辑存活峰值可能完全相同；静态规划不一定减少逻辑 Tensor 存储量。区别在于底层内存分配次数、容量、碎片、分配查找和缓存。预热后，Dynamic Arena 可能保留更多内存，但能避免频繁的底层分配。Python 空闲列表的维护开销可能使它比直接使用 NumPy 分配更慢；这是正常且有价值的观察。

## 6. 统计口径

| 字段 | 含义 |
|---|---|
| logical_peak_bytes | 执行期间存活的中间 Tensor 的逻辑字节数峰值，包括引擎内部输出 Tensor |
| reserved_bytes | Arena 当前保留的底层内存区域容量；Naive 没有 Arena，因此为零 |
| planned_capacity_bytes | 静态串行内存规划大小；并行模式不使用 |
| backing_allocations | 本次运行的底层内存分配次数，不包括外部输出副本 |
| output_copy_bytes | 复制到返回给调用者的独立输出中的字节数 |
| persistent_weight_bytes | 优化后常量占用的字节数 |
| peak_in_use | 本次运行中，Dynamic Arena 存活块占用的对齐后存储量峰值 |
| free_list_hits | 从已有空闲块满足分配请求的次数，不一定等于跨 Tensor 的复用次数 |
| estimated_critical_path_us | 根据实测 Kernel 时长估计的 DAG 依赖路径耗时下界，不包括调度和额外资源约束 |

这些统计不等于进程 RSS，也不包括 NumPy/BLAS 内部工作空间、Python 对象、用于对齐的额外底层内存、输入和解释器开销。不要仅凭 20 次基准运行就对生产性能下结论。

## 7. 范围与非目标

- CPU 后端：静态形状、float32、纯单输出算子。卷积、池化和 Resize 仅支持二维 NCHW。布局类算子（Reshape、Transpose、Slice 等）始终复制到规划输出，而不引入复杂的内存别名。算子清单见 [docs/ONNX-Ops.md](docs/ONNX-Ops.md)。
- Fusion 是图层面的 AddRelu 重写：两个 NumPy ufunc 写入同一个输出，而非原生融合 Kernel。
- 并行执行器使用 ThreadPoolExecutor 和依赖计数。仅支持 Naive 分配，并将所有输出保留到执行结束，避免不安全地套用串行存活区间。GIL 和 BLAS 内部线程可能降低性能。
- Device placement 明确仅支持 CPU。IR lowering 生成解释器调度计划，而不是机器码。analysis/cost.py 是示意性的分析模型，不会自动驱动优化器。
- 不支持动态形状、多输出算子（Split 会被拆分，除外）、控制流、有状态算子、GPU 后端、训练、量化以及完整的 ONNX 规范。Importer 对清单内的算子支持 opset 7–21，遇到不支持的属性或形态会报错并指出节点。本引擎不是生产级实现。
- 同一 Session 的运行由锁串行化。返回结果独立于复用 Buffer。不要向外暴露 Arena View，也不要在运行期间修改输入。

## 8. 验证

核心 CPU 模块已在 Windows、Python 3.11 和 NumPy 2.4.6 环境中通过验证。测试覆盖三种内存策略、图优化与验证、形状推导、并行调度、实际地址复用、Arena 拆分与合并，以及输出持久性。安装 requirements.txt 后，ONNX 测试会将每个支持的算子（约 40 个跨 opset 的单节点用例）与 ONNX reference evaluator 比较，检查形状子图折叠，并对仓库内十张 MNIST 图片分类。真实 ONNX Model Zoo 模型通过 `examples.run_onnx --compare` 与 ONNX Runtime 比对，见 [docs/ONNX-Ops.md](docs/ONNX-Ops.md)。

## 9. 项目结构

包按照模型在引擎中流经的顺序组织：

```text
mini_engine/
  ir/                  1. 图 IR
    tensor.py            TensorType（静态 float32 形状）
    graph.py             Node、Edge、Graph：入边/出边、验证、拓扑排序、修改 API
    shape_inference.py   各算子形状规则 + 全图形状传播
    visualize.py         Mermaid 渲染
  frontend/            模型导入
    onnx_importer.py     ONNX 子集导入器（需要 onnx 包）
  passes/              2. 图优化
    constant_folding.py  fold_batchnorm.py  cse.py  dce.py  fusion.py
    pass_manager.py      运行 Pass 流水线，并在每个 Pass 后校验图
  kernels/             3. 算子实现（NumPy）
    registry.py          算子名 -> Kernel 分发
    elementwise.py       Add/Sub/Mul/Div、Relu、Clip、Sigmoid
    tensor_ops.py        MatMul/Gemm、布局、ReduceMean、Softmax
    nn.py                Conv、池化、BatchNorm、Resize
  memory/              4. 内存管理
    liveness.py          基于出边计算存活区间
    static_planner.py    静态偏移规划器
    arena.py             动态 best-fit Arena（拆分/合并）
    alignment.py         64 字节对齐工具
  runtime/             5. 执行
    session.py           InferenceSession、串行与并行执行器
    profiler.py          Kernel 计时 + Chrome Trace 导出
    report.py            计划表格输出
  analysis/            6. 分析
    cost.py              示意性 roofline 代价模型
    critical_path.py     最长依赖链
examples/              demo、benchmark、ONNX 示例、MNIST 分类、run_onnx（任意 ONNX 模型）、MNIST 输入准备
models/                mnist-12.onnx 和十张 MNIST 测试图片
tests/                 每个包对应一个测试模块（也可用 pytest 运行）
docs/                  ONNX 算子支持说明、GPU 扩展设计练习
```

依赖方向单一：`ir` ← `kernels` ← `passes`、`memory` ← `runtime`；`frontend` 和 `analysis` 只依赖 `ir`。

## 许可证

[MIT](LICENSE)。仓库附带的 MNIST 模型和图片沿用其原始许可证。
