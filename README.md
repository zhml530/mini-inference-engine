# Mini Inference Engine — Fundamentals Lab

一个面向熟悉 C++、ONNX Runtime、CUDA 的工程师的教学版 Python 推理引擎。目标是展示真实的图优化、Tensor Buffer 复用与执行机制，而不是替代生产推理框架。NumPy 是计算 Backend，不负责图调度或我们的 Arena 管理。

## 1. Windows 快速开始

需要 Python 3.10+；无需 GPU、模型下载或 ONNX Runtime。

```powershell
cd mini-inference-engine
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m examples.demo
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m examples.benchmark --runs 100 --warmup 10
```

已有 NumPy 的话直接运行 python -m 命令即可。Linux/macOS 使用相应 Python 环境（.venv/bin/python）。不要从 examples 目录直接执行脚本，使用模块入口。

可选 ONNX 实验（需要额外安装依赖）：

```powershell
python -m pip install -r requirements-onnx.txt
python -m examples.onnx_demo
```

该脚本生成一个小型 ONNX 模型并用自主实现的引擎运行，无须外部下载模型。此路径未在交付环境实际执行，因为未安装 onnx。

## 2. 架构

```mermaid
flowchart TD
    A[Graph IR / Optional ONNX Importer] --> B[Validate and Topological Sort]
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
| 1. Graph IR | ir.py、examples/models.py | 改变节点定义顺序，加非法循环并验证 |
| 2. Compiler | ir.py、optimizer.py | 添加 Identity elimination pass；验证所有外部输出名不变 |
| 3. Graph Optimization | optimizer.py、cost.py | 改变 Pass 顺序、构造常量大 Tensor、增加多用户 Fusion 反例 |
| 4. Memory | memory.py | 手算 live interval 和 offset，再比较实际指针；尝试 best-fit 静态 planner |
| 5. Runtime | runtime.py、kernels.py | 修改 ready queue 优先级，测并行 overhead；阅读 profiler trace |
| 6. Import | importer.py、examples/onnx_demo.py | 导入带固定 shape 的小型 ONNX MLP |
| 7. GPU 扩展 | docs/GPU-Extension.md | 将 allocator / kernel / completion 抽象扩展到 CUDA |

## 4. API 示例

```python
from mini_engine import InferenceSession
from examples.models import model

graph, feeds, reference = model()
s = InferenceSession(graph, optimize=True, memory_strategy="static_plan")
result = s.run(feeds)
print(s.execution_plan())
s.print_memory_plan()
print(s.summary())
s.profiler.export_trace("trace.json")
```

使用 examples.demo 会生成 artifacts/graph-before.mmd、graph-after.mmd、trace.json、memory.json。将 .mmd 内容放入支持 Mermaid 的 Wiki；trace.json 可导入兼容 Chrome Trace 格式的 timeline viewer。

## 5. 核心实验：真实内存复用

examples.models.memory_model 构建如下图（所有中间值 1024 B）：

```mermaid
flowchart LR
    X --> A[Relu A]
    A --> B[Sigmoid B]
    A --> C[Identity C]
    B --> D[Add D]
    C --> D
    D --> Y[Relu Y]
```

在关闭优化时使用顺序 A B C D Y 执行：

| Value | Definition | Last use | Offset |
|---|---:|---:|---:|
| A | 0 | 2 | 0 |
| B | 1 | 3 | 1024 |
| C | 2 | 3 | 2048 |
| D | 3 | 4 | 0 |
| Y | 4 | 5 | 1024 |

闭区间约定：算子正在执行时，其输入和输出同时存活。因此 A/D 可共享 offset 0；B/Y 可共享 offset 1024；C 是独立区间。Y 保留到调用者副本创建后。总规划容量 3072 B，而每个结果单独保留需要 5120 B（不包括输入、权重、外部输出、临时 workspace）。

对比三种策略：Naive 每个 Tensor 独立分配且及时释放；Dynamic Arena 运行时按需求分裂/合并 Free Chunk；Static Plan 在初始化计算 offset，每次执行基于同一预申请 Buffer 创建 NumPy View。实际物理地址通过 ndarray.ctypes.data 和 np.shares_memory 验证。

注意：三种策略的逻辑 live peak 可能完全相同；并非 static plan 必然减少逻辑 Tensor 大小。区别在 backing allocations、容量、碎片、分配查找与缓存。Dynamic Arena 暖机后可保留更多内存但避免底层频繁申请。Python 的 Free List 维护开销可能让它比 NumPy 直接分配更慢，这是正常而有价值的观察。

## 6. 统计口径

| 字段 | 含义 |
|---|---|
| logical_peak_bytes | 执行中活跃的中间 Tensor 逻辑字节数（含引擎内部输出） |
| reserved_bytes | 当前 Arena 保留的 backing region 容量；naive 无 Arena，所以为 0 |
| planned_capacity_bytes | 静态串行规划大小（并行模式不使用） |
| backing_allocations | 本次 run 发生的底层 backing 分配次数，不含外部输出副本 |
| output_copy_bytes | 返回给调用者独立副本的字节数 |
| persistent_weight_bytes | 优化后常量字节数 |
| peak_in_use | Dynamic Arena 本次 run 的对齐后活跃 Chunk 峰值 |
| free_list_hits | 从已有空闲块取得内存的次数，并不等于跨 Tensor 复用次数 |
| estimated_critical_path_us | 按实测 kernel 时长计算 DAG 依赖路径的估计下界，不含调度和额外资源约束 |

这些统计不等于进程 RSS，也不包括 NumPy/BLAS 内部 workspace、Python 对象、对齐 backing 的额外字节、输入和解释器开销。跑 benchmark 时避免盲目依据 20 次运行的数据判断生产性能。

## 7. 范围与非目标

- CPU 后端：静态 shape、float32、单输出纯算子、rank-2 MatMul。Reshape 和 Transpose 总是复制到计划输出，而不是引入复杂 alias。
- Fusion 是图层 AddRelu：使用两次 NumPy ufunc 写同一输出，不是一个真正的 native fused kernel。
- 并行执行器基于 ThreadPoolExecutor 与依赖计数；仅 naive 分配且保留所有输出到执行结束，避免错误套用串行 liveness。GIL/BLAS 内部线程可能使性能变差。
- Device placement 是明确的 CPU-only plan；IR lowering 表现为解释器 dispatch plan，不生成机器码。cost.py 是示意性分析模型，并未自动驱动 optimizer。
- 不支持动态 shape、多输出算子、控制流、状态ful op、GPU backend、训练、量化、完整 ONNX spec。ONNX importer 是 opset 13–17 的有限子集，拒绝部分不支持的属性/形态。非生产级。
- 同一 Session 使用锁串行运行；返回的结果独立于复用缓冲。不要向外泄漏 Arena view 或在 run 期间修改输入。

## 8. 交付验证

核心 CPU 模块在 Python 3.11 / NumPy 2.4.6 的 Windows 环境运行通过。测试覆盖三种内存策略、图优化、图验证、形状推导、并行调度、实际地址复用、Arena Split/Coalesce、输出持久性。ONNX 附加依赖未安装，ONNX 示例留待本地验证。
