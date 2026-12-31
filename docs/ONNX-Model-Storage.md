# ONNX Model Storage：从 Protobuf 文件到可执行计算图

> 面向 Mini Inference Engine 的补充学习笔记。重点是 **模型文件为什么这样设计、具体存了什么、Runtime 如何恢复这些信息**，不是再实现一个完整的 ONNX Runtime。
>
> 阅读目标：能够不依赖 Netron，解释一个 `.onnx` 文件的组成；理解为什么权重、Tensor 描述和计算节点分开；明确 Node 的拓扑顺序约束；实现或审查一个小型 ONNX Model Loader。
>
> 参考规范检索日期：2026-12-31。实验固定 ONNX 1.17.0、ONNX Runtime 1.20.1、IR 9、Opset 17，避免将当前最新规范的所有特性误认为教学引擎已支持。

## 1. First Principles：如果没有 ONNX，我们需要存什么？

假设已经训练好了一个最小的线性层：

$$
Y = \mathrm{ReLU}(XW + B)
$$

- 输入 $X$ 是 $1\times2$ 的 Float32 Tensor，推理前不知道实际数值。
- 权重 $W$ 是 $2\times2$ 的固定矩阵，Bias $B$ 有两个元素。
- 中间值 $M=XW$、$Z=M+B$ 在推理时才生成。
- 输出 $Y$ 的形状是 $1\times2$。

```mermaid
flowchart LR
    X["X: input [1,2]"] --> MM["MatMul"]
    W["W: initializer [2,2]"] --> MM
    MM -->|M| A["Add"]
    B["B: initializer [2]"] --> A
    A -->|Z| R["Relu"]
    R -->|Y| O["Graph output [1,2]"]
```

要让另一个进程、另一种语言、另一台设备执行相同数学过程，至少需要保存四类信息：

| 信息 | 示例 | 为什么必须保存 |
|---|---|---|
| **计算结构** | MatMul → Add → Relu | 知道执行什么计算、依赖什么 |
| **数据契约** | X: FLOAT, [1,2] | 知道调用者提供的输入和预期输出 |
| **常量 payload** | W、B 的真实数值 | 同样的结构搭配不同权重会得到不同结果 |
| **算子语义版本** | 标准 domain 的 Opset 17 | 不同版本可能改变参数、类型、默认属性或数学语义 |

如果用自己的 JSON 表达，可能是这样：

```json
{
  "inputs": [{"name":"X","dtype":"float32","shape":[1,2]}],
  "initializers": [
    {"name":"W","dtype":"float32","shape":[2,2],"data":[1,-2,3,4]},
    {"name":"B","dtype":"float32","shape":[2],"data":[-8,1]}
  ],
  "nodes": [
    {"op_type":"MatMul","input":["X","W"],"output":["M"]},
    {"op_type":"Add","input":["M","B"],"output":["Z"]},
    {"op_type":"Relu","input":["Z"],"output":["Y"]}
  ],
  "outputs": [{"name":"Y","dtype":"float32","shape":[1,2]}]
}
```

这是一个概念模型，不是 ONNX JSON 编码。但它已经抓住了 ONNX IR 的核心设计。

试着把第一行节点读成 `M = MatMul(X, W)`。`"X"` 和 `"W"` 都是名字，但 `X` 要等调用者传入，`W` 的数值已经保存在名为 `"W"` 的 initializer 里。下一行 `Add` 用同样的方式引用刚算出的 `"M"` 和预存的 `"B"`。

JSON 能表达结构，却不适合把几亿个 Float32 参数都转成十进制文本：解析开销、文本长度、精确位模式、类型区分及 NaN/特殊数值的表示都需要额外处理。因此 ONNX 通常选用 **Protocol Buffers (Protobuf) 定义结构和二进制序列化，Tensor 数据使用适合数值的字节表示**。

理解这三层非常重要：

1. **ONNX IR**：计算图有哪些实体、名称作用域、类型、依赖关系。
2. **Operator Schema**：MatMul、Conv、Resize 等究竟表示什么，以及各版本的约束。
3. **Protobuf serialization**：如何把这些对象编码成文件字节并重新读取。

ONNX 是一种可移植的声明式模型表示。它通常不是训练框架的 Python 类快照，也不是已经编译好的 CPU/GPU 可执行程序。

---

## 2. 文件整体结构：ModelProto 是根对象

通常的二进制 `.onnx` 文件，是一个序列化后的 `ModelProto` message。它不是 ZIP，也没有要求使用类似 PE/ELF 的固定文件头、section table 或通用 magic number。扩展名本身不能验证文件是否有效。

```mermaid
flowchart TD
    M["ModelProto"] --> IR["ir_version"]
    M --> OP["opset_import: domain + version"]
    M --> META["producer / model_version / metadata"]
    M --> G["GraphProto"]
    M --> F["FunctionProto: model-local functions"]
    G --> I["input / output: ValueInfoProto"]
    G --> N["node: repeated NodeProto"]
    G --> W["initializer: repeated TensorProto"]
    G --> VI["value_info: intermediate types"]
    G --> SP["sparse_initializer"]
    N --> IO["ordered input / output value names"]
    N --> O["op_type / domain"]
    N --> A["AttributeProto"]
    A --> SG["Optional nested GraphProto"]
    W --> TD["dims / data_type / name"]
    W --> P["raw_data or typed fields or external_data"]
    I --> TP["TypeProto + TensorShapeProto"]
```

下面列出核心字段（字段号来自 schema，不是文件中的固定 byte offset；仅展示子集）。

| Message | 字段（field number） | 在自研引擎中可能映射为 |
|---|---|---|
| ModelProto | ir_version=1, graph=7, opset_import=8, metadata_props=14, functions=25 | Model、版本协商、元数据 |
| GraphProto | node=1, name=2, initializer=5, input=11, output=12, value_info=13, sparse_initializer=15 | Graph、Tensor symbol table |
| NodeProto | input=1, output=2, name=3, op_type=4, attribute=5, domain=7 | Node、Operator descriptor |
| TensorProto | dims=1, data_type=2, name=8, raw_data=9, external_data=13, data_location=14 | Constant Tensor、storage descriptor |
| ValueInfoProto | name=1, type=2 | Value/Tensor descriptor |

一个 C++ Runtime 可能有类似内部结构：

```cpp
// 概念示意，不是 ONNX 生成的 C++ 类。
struct ValueDesc {
    ValueId id;
    std::string name;
    DataType dtype;
    Shape shape;
};

struct Node {
    std::string domain;
    std::string op_type;
    int64_t resolved_schema_version;
    std::vector<ValueId> inputs;
    std::vector<ValueId> outputs;
    Attributes attributes;
};

struct Graph {
    std::vector<ValueDesc> values;
    std::vector<Node> nodes;
    std::unordered_map<ValueId, Tensor> constant_values;
    std::vector<ValueId> inputs, outputs;
};
```

**不要把内部 Graph 的内存布局等同于 Protobuf 文件布局。** Loader 负责将可移植的文件格式转换为适合自研引擎的对象、索引及 buffer。

参考：[ONNX IR](https://onnx.ai/onnx/repo-docs/IR.html)、[官方 onnx.proto](https://github.com/onnx/onnx/blob/main/onnx/onnx.proto)。

---

## 3. Protobuf 到底怎么保存字节？

### 3.1 Schema 和 Wire Format

`.proto` 文件声明字段的编号、类型、是否 repeated、是否嵌套 Message。Protobuf 编译器/语言库生成解析和序列化 API。

每条 wire record 由一个 tag 和对应 value 组成：

$$
tag=(field\_number\ll3)\;|\;wire\_type
$$

tag 使用 Varint 编码。Varint 每个字节有效负载为低 7 bit，最高 bit 表示后面是否还有字节。因此小整数通常只需一个字节；例如十进制 150 编码为 `96 01`（0x16 + 0x01×128）。

| Wire type | 用途 |
|---:|---|
| 0 | Varint，例如 bool/int32/int64/enum |
| 1 | 固定 64-bit，例如 double |
| 2 | Length-delimited，例如 string、bytes、nested message、packed repeated |
| 5 | 固定 32-bit，例如 float |

Wire type 不是 ONNX 的 Tensor dtype。FP32 weight 一般作为 length-delimited 的 raw bytes 保存，而 dtype 在 TensorProto.data_type 中另行描述。

### 3.2 手工拆解一个 TensorProto

构造一个名为 W、shape=[2]、dtype=FLOAT（枚举值 1）、元素 [1.0, -2.0] 的 Tensor。以下是一种合法的 wire 编码（把 dims 以 unpacked Varint 表示；packed repeated 形式也可能合法，具体以实际 serializer 为准）：

```text
08 02                       # dims, field 1 / wire 0, value=2
10 01                       # data_type, field 2 / wire 0, FLOAT=1
42 01 57                    # name, field 8 / wire 2, len=1, ASCII W
4A 08 00 00 80 3F 00 00 00 C0
# raw_data, field 9 / wire 2, len=8, two little-endian FP32 values
```

为什么 raw_data 的 tag 是 `4A`？$(9\ll3)|2=74=0x4A$。每个 float 不需要分别存 field tag，因为整个字节数组被嵌入一个长度明确的字段内。

如果这段 TensorProto 是 GraphProto 的 initializer（field 5，wire 2），它又会被包在新的 tag + length 里面；GraphProto 还会嵌套在 ModelProto.graph（field 7）里。

```mermaid
flowchart LR
    M["ModelProto wire stream"] --> G["graph record: tag 0x3A + length + message"]
    G --> T["initializer record: tag 0x2A + length + message"]
    T --> R["raw_data record: tag 0x4A + length + bytes"]
```

这不是传统固定 header + offset 的文件设计，不能用 `reinterpret_cast<Model*>(file.data())` 完成加载。Message 中字段 tag 是稳定编号，字段排列通常不具有预期的物理 offset；**同一个逻辑对象不保证只有唯一字节编码**。重复字段内部的逻辑顺序（例如 graph.node）仍有语义。

### 3.3 为什么适合版本演进？有什么代价？

- 旧 parser 可以按 wire type 跳过不认识的字段，新增 optional/repeated 字段时通常不破坏基本解析。
- 多语言的 schema 绑定使 Python exporter 与 C++ loader 能共享约定。
- 二进制参数不需要经过十进制转换。
- 但 Protobuf parser 仍需扫描结构、解码、管理 message 内存；大 bytes 字段有可能产生复制。
- **字节能被解析不等于模型能被正确执行。** 新 IR、算子、dtype 或图语义需要 Runtime 真实支持。
- 存储格式和运行时结构可以分离。自研引擎不必手写通用 Protobuf parser，可复用官方 Python `onnx` 或 C++ generated classes；生产应使用安全、维护中的解析器，并限制输入大小/资源。

参考：[Protobuf Encoding](https://protobuf.dev/programming-guides/encoding/)、[Protobuf serialization 非 canonical](https://protobuf.dev/programming-guides/serialization-not-canonical/)。

---

## 4. GraphProto：initializer 和 node 如何连成计算图？

**按名字找值，按位置传参。** `graph.initializer` 和 `graph.node` 是图中的两个独立列表。节点不包含权重矩阵，也不记录权重在列表里的下标。它只在 `node.input` 中写出要用的值的名字。

### 从 MatMul 的两个输入看起

把第 1 节的例子展开，下面是同一个 `GraphProto` 的简化视图（省略类型和形状，直接展示张量数值）：

```text
graph.input
    name="X"
graph.initializer
    name="W"    data=[[1, -2], [3, 4]]
    name="B"    data=[-8, 1]
graph.node
    name="mm"    op_type="MatMul"    input=["X", "W"]    output=["M"]
    name="add"   op_type="Add"       input=["M", "B"]    output=["Z"]
    name="relu"  op_type="Relu"      input=["Z"]         output=["Y"]
graph.output
    name="Y"
```

读到 `mm` 时，沿着每个输入名往回找：

| MatMul 的端口 | 名字匹配到哪里 | 运行时拿到什么 |
|---|---|---|
| `input[0] = "X"` | `graph.input` 中 `name="X"` 的输入声明 | 调用者传入的左矩阵 `[[1, 2]]` |
| `input[1] = "W"` | `graph.initializer` 中 `name="W"` 的 `TensorProto` | 模型提供的右矩阵 `[[1, -2], [3, 4]]` |

所以，**`W` 是 `MatMul` 的输入，却不是这个模型要求调用者提供的输入**。交换 initializer 列表中 `W` 和 `B` 的顺序不影响计算；交换 `MatMul` 的两个输入名则会变成 `W @ X`，在本例中连矩阵维度都不匹配。

### 从预存的权重到运行时的中间值

可以把推理过程想成维护一张“名字 → 张量”的表。开始时，模型提供 `W`、`B`，调用者提供 `X`。每个节点按输入名取值，算完后按输出名登记结果：

| 执行的节点 | 按输入顺序计算 | 表中新增的值 |
|---|---|---|
| `mm` | `MatMul(X, W)`：`[[1×1 + 2×3, 1×(-2) + 2×4]]` | `M = [[7, 6]]` |
| `add` | `Add(M, B)`：`[[7 - 8, 6 + 1]]` | `Z = [[-1, 7]]` |
| `relu` | `Relu(Z)`：把负数置零 | `Y = [[0, 7]]` |

最后，`graph.output` 指定返回名为 `Y` 的值。`M` 和 `Z` 的**名字**存在文件里，**数值**要到推理时才产生。实际引擎可以在加载时就把名字转换为第 2 节的 `ValueId`，不必每次推理都查字符串。

### 图里的边存在哪里？

ONNX 不单独保存 `EdgeProto`。例如，`mm.output[0]` 和 `add.input[0]` 都写着 `"M"`，就表示 `MatMul` 的结果要送到 `Add` 的第一个输入。同理，若另一个节点也读取 `"M"`，图上就多了一条分支：

```mermaid
flowchart LR
    P["MatMul output slot 0"] --> M(("Value M"))
    M --> Q["Add input slot 0"]
    M --> C["Another consumer"]
```

一个 value 可以有多个 consumers；一个 node 可以有多个 input/output。ONNX 用接近 SSA（Single Static Assignment）的语义要求非空 node output 名称在 graph 中唯一。相同名称重复出现在 input/use 和 output/definition 不是重新赋值。

### Node name 不是 Value name

- `node.name` 可为空，是诊断/可读性名称，不应作为连接键。
- `node.op_type` 是算子名，如 `Add`；`node.domain` 指明命名域。
- `node.input[i]` 引用**值**，而不是另一个节点的 `name`；顺序具有算子语义。
- 可选端口若省略，ONNX 允许在相应位置用空字符串 `""`；需要保持位置，而不是直接把 input 列表里的空串全部删除。
- Graph output 是某个已经定义的 value 的引用；它也可以直接引用 graph input 或 initializer，不一定由最后一个 node 生成。

比如 Sub(A,B) 和 Sub(B,A) 的 dependency set 相同，却不是同一个计算。因此建 Producer/Consumer Map 时要区分 **节点依赖** 与 **具体 input slot 的 use**。

### 4.1 关键问题：GraphProto.node 是否已排好序？

**是。合法 ONNX 计算数据流图的 node 列表必须满足拓扑顺序。** 若 A 的输出被 B 消费，A 必须排在 B 前面。普通计算图不允许 cycle。

拓扑顺序不唯一：

```mermaid
flowchart LR
    X["Input X"] --> A["A: Relu"]
    X --> B["B: Neg"]
    A --> C["C: Add"]
    B --> C
```

- 合法：A, B, C。
- 合法：B, A, C。
- 非法：C, A, B（C 读取尚未定义的值）。

Graph initializer 列表的相对顺序没有这样的拓扑意义。也不能认为所有模型按 PyTorch 模块声明顺序存储：exporter 可进行优化、内联、合并，列表只须满足依赖约束。

### 4.2 既然已排序，为什么 Runtime 还要 Topological Sort？

对**未修改且合法**的 flat DAG，顺序遍历文件中的 nodes 足以作正确 sequential execution（前提是 inputs/initializers 已准备且 operator 正确）。但：

1. Loader 仍须校验输入值是否存在、输出是否唯一；不能假设任意来源文件都有效。
2. Graph Pass 会删除、替换或融合节点，可能改变依赖。
3. 进行 Device Partition / parallel scheduling 时，Runtime 需要显式 DAG 和 ready queue，而不是把序列化顺序当唯一执行计划。
4. 生成 liveness intervals 需要最终的执行顺序；并行或异步执行还需根据实际 completion/synchronization 计算生命周期。

Kahn 算法：构建 input dependency edges，维护 indegree 为0的 ready queue，每弹出一个 node 就减少 downstream indegree。若最后未处理所有 nodes，图仍有环或构建依赖错误；未定义 value 应在此前独立报错。复杂度 $O(V+E)$。同一个 producer 多次传到同一 consumer 的多个 slot 时，edge 去重和 indegree 更新必须一致。

### 4.3 Control Flow 为什么不违反 DAG？

ONNX `If`、`Loop`、`Scan` 的 graph-valued attributes 描述子图。Loop operator 具有重复执行子图和 loop-carried state 的语义，而不是在顶层图中加一条反向 edge。子图可读取外层作用域中合法可见的 values；每个子图构建独立的局部定义/依赖视图，并检查控制流算子的输入输出 schema。

所以顶层 DAG 顺序遍历的 Loader 不能直接 flatten 所有子图并执行。如果 Mini Inference Engine 目前只支持 flat static graph，**明确拒绝 nested graphs 是合理工程边界**。

参考：[ONNX IR Graph / Node 约束](https://onnx.ai/onnx/repo-docs/IR.html#graphs)。

---

## 5. NodeProto 与 AttributeProto：描述算子，不保存 Kernel

以 Conv2D 为例：

```yaml
name: conv0
domain: ""
op_type: Conv
input: [X, W, B]
output: [Y]
attribute:
  - {name: kernel_shape, ints: [3, 3], type: INTS}
  - {name: strides, ints: [2, 2], type: INTS}
  - {name: pads, ints: [1, 1, 1, 1], type: INTS}
  - {name: group, i: 1, type: INT}
```

这里的 YAML 仅表示对象内容，不是可直接加载的 ONNX 文件。属性可能是 INT、FLOAT、STRING、TENSOR、GRAPH 及相应列表，或其他规范支持的类型；读取 `AttributeProto.type` 后按实际字段解析。缺省属性由 operator schema 定义，不要只凭属性列表有无决定所有行为。

| 对比 | Node input | Node attribute |
|---|---|---|
| 角色 | 值或数据依赖 | 当前节点的静态配置 |
| 编码方式 | Value name reference | AttributeProto literal |
| 可以来自上游 node | 可以 | 不可以作为普通 dataflow 引用 |
| 例子 | X、W、B | strides、pads、group |

不要假设同一个参数永远属于 input 或 attribute。比如不同 Opset 的 Resize、Slice、Squeeze 可能改变参数表达方式，因此 Import 时要先解析 operator schema 版本。

Node 不内嵌 cuDNN 算法、SIMD 指令、GPU Kernel、线程池配置、设备指针、分配地址。通常这些由 Runtime 根据设备、dtype、shape、operator 支持范围选择。较新 IR 可以携带设备配置等描述，**不等价于已编译的 kernel 或可直接复用的 runtime execution plan**。

---

## 6. TensorProto：模型权重和常量到底怎么存？

TensorProto 包含名称、维度、元素类型及真实数据。数值 payload 有三类主要表示：

| 存储方式 | 字段 | 核心特点 |
|---|---|---|
| Type-specific fields | float_data, int32_data, int64_data, double_data, uint64_data, string_data | 按 schema 编码；不是所有 dtype 都拥有同名字段 |
| Raw bytes | raw_data | 数值 tensor 的紧凑字节序列 |
| External data | data_location=EXTERNAL + external_data | payload 放在外部文件，TensorProto 保存定位信息 |

### 6.1 Raw bytes 的布局

取权重：

$$
W=\begin{bmatrix}1&-2\\3&4\end{bmatrix}
$$

`dims=[2,2]`、`data_type=FLOAT`。对于常规 dense Float32，行优先（最后一维变化最快），小端序，payload 是 16 bytes：

| Byte offset | Value | IEEE 754 binary32 little-endian |
|---:|---:|---|
| 0 | 1.0 | 00 00 80 3F |
| 4 | -2.0 | 00 00 00 C0 |
| 8 | 3.0 | 00 00 40 40 |
| 12 | 4.0 | 00 00 80 40 |

行优先只定义线性元素顺序，不赋予 NCHW/NHWC 语义。Conv 的 W 通常根据 schema 是 [out_channels, in_channels/group, kH, kW]；其他 op 对轴的解释可能不同。Runtime 可以 reorder/repack 权重以适应 kernel。

对于固定 bit width、普通 dense tensor：

$$
N=\prod_i d_i,\qquad bytes=\left\lceil\frac{N\times bits}{8}\right\rceil
$$

要区别 rank-0 scalar 的 dims=[]（乘积为1）、某维为0的 empty tensor（元素数0）。Initializer 的具体维度必须是合法整数，不能用负数或动态维度占位。计算乘积/bytes 时防整数溢出。

特殊情况：
- `float_data` 中的 FLOAT 值可由 Protobuf decoder 直接解析；对于 FLOAT16/BFLOAT16 等使用 int32_data 的类型，低位承载位模式，不能直接把 int32 数值 cast 成浮点值。
- `STRING` 使用 string_data，不是固定宽度 raw/external byte arrays；复数有自己的实部虚部编码。
- INT4/UINT4 等低 bit 特殊类型按 ONNX 规范打包，同字节中低 nibble 放先出现元素、高 nibble 放下一元素；奇数元素需处理填充。INT4 是数值格式，不代表任何执行 provider 自动获得 INT4 加速。
- SparseTensorProto 使用 values、indices、dims 表示稀疏数据，不能直接当 dense raw_data。

Python 里优先使用 `onnx.numpy_helper.to_array` 处理支持的 TensorProto，而不是无条件 `np.frombuffer(raw_data, dtype=np.float32)`。后一种只适用于已经明确是 FLOAT + raw_data + 正确长度的简单子集。

### 6.2 模型文件大小与推理内存不是一回事

20M 权重元素（忽略 metadata、其他常量、padding、量化 scale 等）：

| 存储精度 | 权重 payload | 单位 |
|---|---:|---|
| FP32 | 80 | MB（十进制） |
| FP16/BF16 | 40 | MB |
| INT8 | 20 | MB |
| Packed INT4 | 10 | MB |

一个 80MB CV 模型中删除大量纯计算/预处理节点，却保留绝大多数参数，文件体积可能变化很小；推理时却可显著减少中间 activation、全帧 NCHW buffer、内存读写、算子 dispatch。这正是计算图优化和存储压缩的差异。

运行时内存预算还包括：解析对象及临时 copies、weights 的 device copy/prepack、input/output/intermediate activations、workspace、allocator/Arena 对齐、并发请求 state。

```mermaid
flowchart TD
    D["Model bytes on disk"] --> P["Parsed protobuf / external storage refs"]
    P --> W["Runtime constant weights: CPU or GPU"]
    W --> K["Optional prepacked / transformed weights"]
    P --> G["Runtime graph and descriptors"]
    G --> A["Activation / workspace arena"]
    K --> RUN["Execution"]
    A --> RUN
```

删除节点与 buffer reuse 不保证节省模型文件体积；量化减少 static bytes 也不保证 E2E 延迟同比下降。

---

## 7. Initializer、Constant、ValueInfo 的边界

### 7.1 Initializer 是 graph 中预先提供的命名值

W、B、BatchNorm statistics、Normalize 的 mean/std、Reshape 的目标 shape、quantization scale/zero point，都可能保存在 graph.initializer。

它们不是 operator 节点。本来无需执行 kernel 即有数据。

但存在重要例外：**同一个名字在 graph.input 与 initializer 中同时出现时，表示有默认 tensor 的输入**（具体 override 由 Runtime 支持政策决定）。旧 IR 还有要求 initializer 出现在输入列表的历史约定；IR 4+ 顶层常量通常只在 initializer 中出现。做 Constant Folding 时不能把允许 caller override 的 initializer 当不可变常量。

### 7.2 Constant Node 是计算图中产生常量的节点

```yaml
node:
  - op_type: Constant
    output: [W]
    attribute:
      - name: value
        type: TENSOR
        t:
          dims: [2, 2]
          data_type: FLOAT
          raw_data: "<16 bytes>"
```

| | Initializer | Constant Node |
|---|---|---|
| 定义位置 | graph.initializer | graph.node |
| value 名称 | TensorProto.name | node.output |
| 数据位置 | TensorProto | AttributeProto 内的 TensorProto 或其他常量字段 |
| 优化处理 | 初始化阶段 prepare | 可将符合 schema 的 constant 折叠成 initializer |

Constant 属性中的 TensorProto.name 未必是 node output 名称，构建表时使用 node.output。若名称发生碰撞，应拒绝或安全重命名，不能覆盖另一个定义。

### 7.3 ValueInfoProto 只有描述，不存 Tensor payload

```yaml
input:
  - name: X
    type:
      tensor_type:
        elem_type: FLOAT
        shape:
          dim:
            - dim_value: 1
            - dim_value: 2
```

在 IR 里，shape 的一个 dimension 可以有三种状态：

| 状态 | 示例 | 含义 |
|---|---|---|
| dim_value | 224 / 0 | 已知长度，0 是有效长度 |
| dim_param | "batch" | Symbolic dimension；值将在实际 input/shape inference 等阶段确定 |
| 未声明二者 | ? | 未知维度，不是 0 |

Tensor type 中**未设置 shape 字段**代表 rank 未知；存在 shape 但 dim 列表为空代表 rank-0 scalar。顶层 graph 的 inputs/outputs 按 IR 应有类型/shape（rank 已声明）。中间值的 `value_info` 可能不存在或部分未知，`onnx.shape_inference.infer_shapes` 可补充可推断信息，但并不保证能求解任意 dynamic/runtime data-dependent shape。

此外 TypeProto 不局限于 dense tensor，还可描述 sequence/map/optional/sparse tensor 等。Mini Engine 当前如果只支持静态 dense tensor，不应把所有类型强行映射到 ndarray。

### 7.4 在 Runtime 的三个不同阶段

| 数据类别 | Load time | Run time |
|---|---|---|
| Graph descriptor / Node / ValueInfo | 解析并构建 IR | 供调度/选择 kernel 使用 |
| Constant initializers | 读取、校验、prepare/prepack | 只读访问或依 override 政策处理 |
| Dynamic inputs / intermediate values | 只有 descriptor 或 shape 推断 | caller 提供 / kernel 计算并分配 buffer |

---

## 8. IR Version、Opset 和 Model Version

```yaml
ir_version: 9
producer_name: "my-exporter"
producer_version: "0.1"
model_version: 3
opset_import:
  - domain: ""
    version: 17
```

| Version | 管什么 | 例子 |
|---|---|---|
| ir_version | 图结构和语义约束的兼容性 | initializer/input 规则、类型/函数能力随 IR 演进 |
| opset_import | 每个 domain 中允许的算子集合及语义版本 | 标准 ONNX domain 17 |
| model_version | 作者定义的版本追踪 | 模型 release 3 |
| producer_version | 导出工具版本 | 某 exporter 0.1 |

一个模型的 opset=17 并不代表每个 op 的 since_version=17。应在对应 domain 的 schema registry 中找到该 import version 下可用、最近一次定义的算子 schema。例如 `onnx.defs.get_schema("Relu", 17, "")` 可查询其实际 since_version。

Runtime kernel registry 还须检查 dtype、device、opset 范围、layout 等约束。支持读取 IR 9 并不等于支持 Opset 17 的每个节点。支持某个 custom op 的名字也不等于知道它的数学语义。非标准 domain/custom ops 必须有对应实现或可展开且受支持的 model-local function。

**不要为绕过报错而只改 model.ir_version 或 opset_import 的数字。** 这不会转换 operator signature 或数学语义。使用真正的版本转换器（其覆盖亦有限）或者重新导出并做数值回归。

参考：[ONNX operator sets/versioning](https://onnx.ai/onnx/repo-docs/Versioning.html)、[Resize schema versions](https://onnx.ai/onnx/operators/onnx__Resize.html)。

---

## 9. External Data：为什么大模型往往不是单一 .onnx 文件？

Protobuf 序列化 message 存在约 2 GiB 的实际大小限制（具体语言实现还有各自限制）。大模型把全部 weight bytes 塞进一个 ModelProto 既会触及限制，也不利于加载/按需访问。ONNX 支持将权重数据外部化：

```text
model/
  model.onnx          # 图 + TensorProto 元数据和数据位置
  weights.bin         # 可以聚合多个 tensor 的原始 payload
```

一个 initializer 的逻辑内容：

```yaml
name: W
dims: [2, 2]
data_type: FLOAT
data_location: EXTERNAL
external_data:
  - {key: location, value: "weights.bin"}
  - {key: offset, value: "0"}
  - {key: length, value: "16"}
```

`location` 相对于 ONNX model 文件所在目录；offset/length 单位是 bytes，值编码为字符串。多个 tensor 可以有不同 offset/length 引用同一个文件，也可以不同文件。若未提供 offset 从起点读取；未提供 length 时依据规范/实现处理剩余数据，稳健 loader 应同时根据 tensor 元素数验证预期长度。可选 checksum 是对应文件 SHA-1（完整性线索，不是信任/签名），生产包可额外使用经验证的 SHA-256 manifest。

```mermaid
flowchart LR
    O["model.onnx"] --> T1["W: offset=0, length=16"]
    O --> T2["B: offset=16, length=8"]
    T1 --> F["weights.bin: 0..15 W; 16..23 B"]
    T2 --> F
```

实际保存时 offset 由 exporter 决定，上图只是一个无填充示例。

### 9.1 mmap 和 lazy loading

External Data 便于通过文件 offset 读取某段权重，可能使用 memory mapping 避免一次性复制。规范推荐有利于页映射的 offset alignment（通常 POSIX 4KiB、Windows 分配 granularity 通常64KiB），但不是所有文件都对齐，loader 可映射包含该范围的对齐起点后再在映射区内偏移。

`onnx.load(path, load_external_data=False)` 查看 protobuf 结构和外部引用，不主动把 payload 读入。默认 `onnx.load(path)` 会加载外部数据到 TensorProto（具体转换行为由库版本决定），不等于零拷贝；在 CPU/GPU runtime 中还可能发生 device transfer 和 repack。

安全边界：
- External 路径应为模型包内合法相对路径；拒绝目录穿越、绝对路径和逃逸 symlink。
- 检查 offset/length 非负、相加不溢出、不超过文件大小、符合 dtype 和 shape；不要信任任意元数据申请大内存。
- 发布与回滚把 model graph 与 external data 当作**同一个版本化 artifact**，验证 manifest，不能只替换 .onnx 文件。
- 对超过 2 GiB 的模型使用 `onnx.checker.check_model(path)` 的路径方法，而不是将完整巨型模型对象重新序列化后检查。

参考：[ONNX External Data](https://onnx.ai/onnx/repo-docs/ExternalData.html)、[Protobuf Limits](https://protobuf.dev/programming-guides/proto-limits/)。

---

## 10. 从 ModelProto 到 Mini Engine：Loader 的设计

```mermaid
flowchart TD
    F["ONNX file (+ weights.bin)"] --> A["Parse Protobuf"]
    A --> V["Structural validation + IR/opset policy"]
    V --> C["Import values, types, initializers"]
    C --> N["Import op types, attributes, input/output slots"]
    N --> D["Resolve names / build def-use"]
    D --> I["Shape inference where supported"]
    I --> O["Graph passes: fold, CSE, DCE, fusion"]
    O --> T["Revalidate / topo sort"]
    T --> M["Liveness and memory planning"]
    M --> K["Kernel dispatch / execution plan"]
    K --> E["Run(inputs) -> graph outputs"]
```

Loader 本身不应负责执行 MatMul。将解析/validate/graph transformation/runtime plan 分成阶段有几个好处：错误易定位，graph pass 可独立测试，不同 storage format 可映射进相同内部 IR，并且 plan 可以缓存但需绑定模型/设备/配置版本。

### 10.1 构建 def-use 的正确姿势

对 flat graph：

1. 先声明 graph inputs 与 initializers，识别合法默认输入重叠。
2. 建立每个非空 node output 的唯一 producer 与 output slot；输入、initializer 和 node output 的名称冲突需拒绝。
3. 对每个 node input slot 建 use list；找不到定义时 early fail。对于原始 ONNX 列表，检查 producer.index < consumer.index。
4. 保留 graph outputs 的名称与声明顺序，并把它们算作结果使用，以保证生命周期覆盖 Run 返回。
5. 完成 graph rewrites 后重建或增量更新 def-use，必要时重排拓扑。

定义和使用不仅用于调度：
- Constant Folding：所有输入来自不可覆盖的常量且 op 确定，才可能计算并替换。
- CSE：计算语义、输入、attrs、版本等一致，才能合并。
- DCE：从 graph outputs 反向标记必要 producer，删未使用节点（还需考虑控制流/副作用语义边界）。
- Arena：value 的 first/last-use 关联 schedule；graph output 保留至调用者可用。内存复用是物理 buffer 复用，不是在 SSA graph 中用同一 Value 名重新定义。

示意：`MatMul -> Add -> Relu` 中 M 在 Add 完成后可考虑释放，Z 在 Relu 完成后可考虑释放；若 M 还有另一个后续 consumer，不允许提前 reuse。异步 GPU kernel 需要等 completion，不能仅按提交顺序判断。

### 10.2 当前教学引擎的建议支持边界

| 能力 | 当前建议 |
|---|---|
| Flat, static-shape dense graph | 重点掌握，作为 loader/优化/内存计划契约 |
| Graph output 直接引用 input/initializer | 应支持或显式校验，简单边界用例 |
| Empty optional input/output | 保留 slot，按具体 op 支持能力校验 |
| Float32 / 常用整数 Tensor | 使用 helper 按 dtype 转换；支持表显式记录 |
| Shape symbolic / dynamic shape | 明确标记不支持，不能静默把未知维当1 |
| Input + initializer override | 选择支持默认值或拒绝，不静默 fold |
| External data | 优先官方 loader；超大权重 lazy/mmap 后续按需深入 |
| Sparse / sequence / map / nested graphs / custom ops | 按需支持，默认给用户明确错误，而非默默忽略 |
| 异构 graph partition / TensorRT EP | 属于 execution architecture，非本次 storage 补充目标 |

这些是设计建议，未假定你的 repo 现有类名或已支持的 feature。

---

## 11. 实验 A：从 Python 生成一个真实 ONNX 文件，再读出来

安装（独立 venv，Python 3.10–3.12）：

```bash
python -m pip install onnx==1.17.0 onnxruntime==1.20.1 "numpy>=1.26,<3"
```

以下代码生成模型，同时对 inline payload、external data、节点顺序和数值做验证。不需要 PyTorch 或大型权重。

```python
import copy
import struct
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

root = Path(tempfile.mkdtemp(prefix="onnx-storage-lab-"))
print("artifacts:", root)

# 1. 构造 Graph; graph inputs/outputs 只声明接口。
X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2])
Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2])

W = numpy_helper.from_array(
    np.array([[1, -2], [3, 4]], dtype=np.float32), name="W"
)
B = numpy_helper.from_array(
    np.array([-8, 1], dtype=np.float32), name="B"
)
nodes = [
    helper.make_node("MatMul", ["X", "W"], ["M"], name="mm"),
    helper.make_node("Add", ["M", "B"], ["Z"], name="add"),
    helper.make_node("Relu", ["Z"], ["Y"], name="relu"),
]
graph = helper.make_graph(nodes, "linear_relu", [X], [Y], [W, B])
model = helper.make_model(
    graph,
    producer_name="storage-lab",
    opset_imports=[helper.make_opsetid("", 17)],
    ir_version=9,
)
onnx.checker.check_model(model)

inline = root / "model.onnx"
onnx.save_model(model, inline)

# 2. 从文件恢复结构，观察 bytes 和 TensorProto。
loaded = onnx.load(inline)
print("IR:", loaded.ir_version)
print("opsets:", [(s.domain, s.version) for s in loaded.opset_import])
print("nodes:", [(n.op_type, list(n.input), list(n.output))
                 for n in loaded.graph.node])

for t in loaded.graph.initializer:
    a = numpy_helper.to_array(t)
    print(t.name, list(t.dims), a.dtype, a.tolist(),
          "raw_data:", t.raw_data.hex(" "))
w = loaded.graph.initializer[0]
assert w.raw_data == struct.pack("<4f", 1, -2, 3, 4)
assert len(w.raw_data) == 16

# 3. 手工 wire record 的解析（合法 TensorProto 的一种编码）。
wire = bytes.fromhex("08 02 10 01 42 01 57 4A 08 00 00 80 3F 00 00 00 C0")
wire_tensor = onnx.TensorProto()
wire_tensor.ParseFromString(wire)
assert wire_tensor.name == "W"
np.testing.assert_array_equal(numpy_helper.to_array(wire_tensor), [1., -2.])
print("wire example:", wire_tensor.SerializeToString().hex(" "))

# 4. 故意破坏拓扑顺序。
bad = copy.deepcopy(loaded)
old_nodes = [copy.deepcopy(n) for n in bad.graph.node]
bad.graph.ClearField("node")
bad.graph.node.extend([old_nodes[1], old_nodes[0], old_nodes[2]])
try:
    onnx.checker.check_model(bad)
except onnx.checker.ValidationError as exc:
    print("expected checker error:", str(exc).splitlines()[0])
else:
    raise AssertionError("checker failed to reject invalid topological order")

# 5. External Data，使用独立副本，显式让所有 raw weights 外置。
external = root / "external.onnx"
onnx.save_model(
    copy.deepcopy(loaded), external,
    save_as_external_data=True,
    all_tensors_to_one_file=True,
    location="weights.bin",
    size_threshold=0,
)
meta = onnx.load(external, load_external_data=False)
for t in meta.graph.initializer:
    info = {kv.key: kv.value for kv in t.external_data}
    print("external ref:", t.name, info)
    assert t.data_location == TensorProto.EXTERNAL
    assert not t.raw_data
onnx.checker.check_model(str(external))
restored = onnx.load(external)
for a, b in zip(loaded.graph.initializer, restored.graph.initializer):
    np.testing.assert_array_equal(numpy_helper.to_array(a),
                                  numpy_helper.to_array(b))

# 6. ORT 验证两种文件表示得到相同结果。
x = np.array([[1, 2]], dtype=np.float32)
expected = np.maximum(x @ numpy_helper.to_array(W)
                      + numpy_helper.to_array(B), 0)
for path in (inline, external):
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    y, = session.run(["Y"], {"X": x})
    np.testing.assert_allclose(y, expected, rtol=1e-6, atol=1e-6)
    print(path.name, "output:", y.tolist())
print("inline bytes:", inline.stat().st_size)
print("external protobuf bytes:", external.stat().st_size)
print("external weight bytes:", (root / "weights.bin").stat().st_size)
print("PASS")
```

预期数学结果：XW=[7,6]，加 B=[-8,1] 得[-1,7]，Relu 后 Y=[0,7]。W 与 B 共24 bytes，外部 weights.bin 应包含这24 bytes 的有效数据（工具实现可能引入 padding；此实验使用常规单文件 helper）。

### 实际运行结果（2026-12-31）

在 Linux x86_64、Python 3.12.16、NumPy 2.6.0、ONNX 1.17.0、ORT 1.20.1 CPUExecutionProvider 中，直接提取并运行本文件的两个 Python code blocks，全部通过。关键结果：

```text
IR: 9; opset: 17
W raw_data: 00 00 80 3f 00 00 00 c0 00 00 40 40 00 00 80 40
checker rejected invalid topological order
external W: offset=0, length=16
external B: offset=16, length=8
model.onnx output: [[0.0, 7.0]]
external.onnx output: [[0.0, 7.0]]
inline bytes: 191
external protobuf bytes: 271
external weight bytes: 24
PASS
PASS: importer caught invalid order
```

注意小模型的 external 总大小 271+24=295 bytes，反而大于 inline 的191 bytes；外部引用有 metadata 开销。External data 的价值是分离 payload、避免大 message 限制并改善访问策略，**不是压缩算法**。文件大小仅适用于上述软件版本与样例，不是一般模型的预测公式。

用 xxd（Linux/WSL）或 PowerShell `Format-Hex` 查看文件；inline 中可搜索 16-byte W 的序列，但不能假设每次保存都在相同 offset。也可运行 `print(loaded)` 观察 Protobuf 的可读文本表示，注意大模型不要直接打印整个 raw_data。

---

## 12. 实验 B：构建 Mini Loader 的 Producer/Consumer Map

这个函数只支持 flat graph 的 def-use 与原始顺序校验，**不实现完整 ONNX Checker、shape inference、kernel registry 或控制流**。建议先调用官方 checker，再在 importer 层做自研引擎 capability 校验。

```python
from collections import defaultdict

def build_def_use(graph):
    # roots: graph input 和 initializer，重叠需在 API 层决定 override。
    roots = {}
    for inp in graph.input:
        if not inp.name or inp.name in roots:
            raise ValueError(f"invalid or duplicate input: {inp.name!r}")
        roots[inp.name] = "input"
    initializers = set()
    for t in graph.initializer:
        if not t.name or t.name in initializers:
            raise ValueError(f"invalid or duplicate initializer: {t.name!r}")
        initializers.add(t.name)
        roots[t.name] = "default_input" if t.name in roots else "constant"
    if graph.sparse_initializer:
        raise NotImplementedError("sparse initializers not supported")

    producer = {}     # value -> (node index, output slot)
    consumers = defaultdict(list)  # value -> [(node index, input slot)]
    for i, node in enumerate(graph.node):
        if any(a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
               for a in node.attribute):
            raise NotImplementedError("nested graph not supported")
        for j, name in enumerate(node.output):
            if not name:
                continue
            if name in roots or name in producer:
                raise ValueError(f"duplicate definition: {name}")
            producer[name] = (i, j)

    for i, node in enumerate(graph.node):
        for j, name in enumerate(node.input):
            if not name:
                continue   # 不把空端口建边，不修改原 input list
            if name not in roots:
                if name not in producer:
                    raise ValueError(f"undefined value: {name}")
                if producer[name][0] >= i:
                    raise ValueError(f"not topologically sorted: {name}")
            consumers[name].append((i, j))
    graph_outputs = [v.name for v in graph.output]
    for name in graph_outputs:
        if name not in roots and name not in producer:
            raise ValueError(f"undefined graph output: {name}")
    return roots, producer, dict(consumers), graph_outputs

roots, producers, uses, outputs = build_def_use(loaded.graph)
print(roots, producers, uses, outputs)
assert producers["M"] == (0, 0)
assert uses["M"] == [(1, 0)]
assert outputs == ["Y"]
try:
    build_def_use(bad.graph)
except ValueError:
    print("PASS: importer caught invalid order")
else:
    raise AssertionError("invalid order accepted")
```

紧接实验 A 执行（沿用 `onnx`、`loaded` 和 `bad`）。扩展到你的 Mini Inference Engine 时，可将 string name intern 为稳定的 ValueId，执行阶段使用 vector/array 索引，避免反复哈希字符串。Importer 最好与内部 graph pass 的验证器共享 invariants，但原始序列化顺序与优化后 schedule 是两个阶段。

---

## 13. 与其他模型格式的区别

| 格式 | 核心职责 | 与 ONNX 的区别 |
|---|---|---|
| ONNX | 可移植计算图、算子语义、tensor data | Runtime 需解释/优化/选择 kernel |
| SafeTensors | 命名 tensor 的 dtype、shape、数据位置和权重 bytes | 通常不含完整可执行算子图，架构需外部配置/代码 |
| PyTorch state_dict checkpoint | 框架权重等状态 | forward 定义通常来自代码；序列化安全/兼容需按具体格式处理 |
| GGUF | ggml/llama.cpp 等生态的模型 metadata、tensor 数据和相关配置 | 面向特定 runtime/量化布局；不等于 ONNX 通用 operator DAG |
| TensorRT serialized engine | 针对具体软件/硬件/config 构建的执行产物 | 包含编译/优化结果，兼容性受版本、设备和构建选项影响 |
| ORT format | ONNX Runtime 的部署表示 | 不是所有 Runtime 都可直接当作 ONNX 读取 |

**模型文件是跨进程契约，运行时执行计划是根据特定环境生成的实现。** 不要用文件扩展名猜实际 dtype、量化算法、GPU kernel 或性能。

---

## 14. 自测：学到什么程度可以收尾？

| 问题 | 回答要点 |
|---|---|
| 为什么 ONNX 不需要 Edge 数组？ | operator input/output 通过 value name 连接，恢复 def-use 即可。 |
| node 列表是否已拓扑排序？ | 合法 ONNX 必须满足拓扑序；依赖不唯一，图重写需再验证。 |
| 一个 initializer 是一个 node 吗？ | 不是；它是 graph 已经提供的 value，Constant 才是 operator node。 |
| 为什么 TensorProto 与 ValueInfo 分开？ | 后者是类型/shape 契约，前者有静态值 payload。 |
| dims=[] 与 dims=[0] 是否一样？ | 不同，scalar 有1元素，长度0的向量没有元素。 |
| 4 字节 raw data 代表什么？ | 没有 dtype/shape/encoding 不能确定。 |
| 4B FP16 参数为何经常独立 weights 文件？ | 约8GB payload，普通单 Protobuf message 不能承载；external data。 |
| ONNX 已排序为什么仍需 graph liveness analysis？ | 知道依赖不代表知道最后一次 use 与 buffer 生命周期。 |
| 只改 opset 数字能否让旧 Runtime 支持新 Resize？ | 不能，需要真实语义转换/重新导出和数值验证。 |
| 解析文件成功是否意味着 model 可推理？ | 否，还需要 IR/schema/dtype/operator kernel 与 shape 特性支持。 |

**实践验收**：
- [ ] 从二进制 .onnx 文件读取 ModelProto，打印所有 input/output、initializers 与 nodes。
- [ ] 手工解码一个小 TensorProto 的 tag、length 与 raw_data。
- [ ] 构造一个未排序的非法图并看到 checker 报错。
- [ ] 将 inline 权重转成 external data 再加载，证明两者输出相同。
- [ ] 将读取过程映射到自己的 Graph、Value、Tensor、Node、def-use 和 execution plan。
- [ ] 明确当前 Mini Inference Engine 支持与拒绝的模型边界。

## 参考资料

- [ONNX IR Specification](https://onnx.ai/onnx/repo-docs/IR.html)
- [ONNX Protobuf schema](https://github.com/onnx/onnx/blob/main/onnx/onnx.proto)
- [ONNX Serialization](https://onnx.ai/onnx/api/serialization.html)
- [ONNX External Data](https://onnx.ai/onnx/repo-docs/ExternalData.html)
- [ONNX Versioning](https://onnx.ai/onnx/repo-docs/Versioning.html)
- [ONNX Checker](https://onnx.ai/onnx/api/checker.html)
- [ONNX NumPy Helper](https://onnx.ai/onnx/api/numpy_helper.html)
- [ONNX Shape Inference](https://onnx.ai/onnx/repo-docs/ShapeInference.html)
- [Protobuf Wire Encoding](https://protobuf.dev/programming-guides/encoding/)
- [ONNX Runtime model format](https://onnxruntime.ai/docs/performance/model-optimizations/ort-format-models.html)

