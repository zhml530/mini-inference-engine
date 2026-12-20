# GPU Extension：从 CPU Runtime 走向 CUDA Runtime

这是一份练习设计，不是已经实现的 GPU 后端。

## 1. 抽象边界

- TensorType 加入 device、dtype、layout。
- Allocator 接口定义 alloc(size, alignment, stream) / retire(handle, completion)。
- CPU 完成条件是 kernel 函数返回；GPU 完成条件是 stream ordering 或 event。
- Kernel Registry 接受 device、dtype、op、stream 并选择 kernel。
- Device Placement 根据 backend capability 分区；跨 device 插入显式 copy。

## 2. 不能直接复用串行 live interval

```mermaid
sequenceDiagram
    participant H as Host
    participant S1 as GPU Stream 1
    participant S2 as GPU Stream 2
    H->>S1: Launch last reader of A
    H->>S1: Record event E
    H->>S2: Wait E
    H->>S2: Launch writer of D reusing A
```

只有所有旧访问在新写入之前完成，两个 Value 才可复用同一 Buffer。多个消费者分布于不同 stream 时需要为每个相关完成点建立依赖，不能只等待一个任意 event。新增复用约束可能牺牲并行度。

## 3. 实验步骤

1. 使用 CuPy 实现同一批纯算子的 CPU/GPU 对照。
2. 先使用单 stream；让 allocator 保持 GPU allocation 对象的所有权。
3. 增加两个 stream 和独立分支；不允许共享可写缓冲。
4. 增加 completion event，建立跨 stream 依赖后再复用内存。
5. 使用 CUDA event 统计设备时间，用 host wall clock 统计完整延迟。
6. 比较逐算子同步、单 stream 无 host 同步、multi-stream event scheduling。

验收：随机输入对照 NumPy，在高频调用中无数据损坏，输出副本在下次 run 之后仍正确；记录 device allocation、reserved/used、peak workspace 和 end-to-end latency。不要将 Python enqueue 时间误作 GPU kernel 时间。
