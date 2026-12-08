# forest-p

面向 PyTorch 模型训练的 Python 加速框架。启动时自动选择设备，训练中学习算子路径，集群中按设备速度和网络状况动态分配样本。

## 架构一览

```mermaid
flowchart TD
    model["Python 模型<br/>PyTorch 求导与优化器"]
    probe["启动探测<br/>硬件 · 驱动 · PyTorch"]
    local["单设备训练<br/>在线选择算子实现"]
    pool["异构集群 · cluster.launch<br/>登记设备与批次分片"]
    kernels["设备计算<br/>PyTorch / Metal / CUDA"]
    sync["训练同步<br/>梯度归并与参数更新"]

    model --> probe
    probe -->|"CUDA → MPS → CPU"| local
    probe -->|"各主机 CPU 与可用 GPU"| pool
    local --> kernels
    pool --> kernels
    pool --> sync
    sync -.->|"实测反馈"| pool
```

| 计算路径 | 算子实现 | 已验证环境 |
| --- | --- | --- |
| Apple MPS / Metal | 残差 RMSNorm。M5 特化覆盖前馈、注意力、QKV 反向、RMSNorm 与词嵌入 | macOS M5 单卡、编译训练和同机 CPU＋GPU |
| NVIDIA CUDA | 原生 CUDA PyTorch。可选扩展提供融合残差 RMSNorm | Windows 11＋RTX 4080 单卡 FP32／BF16 |
| CPU | 原生 PyTorch 算子，可参与异构训练 | macOS 与 Ubuntu x86-64 |

`forest_p.device` 返回自动选择的设备，`forest_p.environment` 提供探测结果。已经放置的张量在原设备执行，不满足融合条件时回退到原生实现。标准数据并行可走独立的 `distributed_session`（DDP／NCCL 或 Gloo）。仓库中的 Rust 矩阵与向量执行器单独构建。

## 算法设计

### 在线算子编排

```mermaid
flowchart TD
    shape["匹配形状、精度与求导条件"]
    trial["交替测试当前实现与候选<br/>每步照常执行训练更新"]
    test{"通过改选门槛？"}
    switch["采用候选实现"]
    keep["保留当前实现"]
    watch["复用选路<br/>监测耗时与调用变化"]

    shape --> trial --> test
    test -->|"通过"| switch --> watch
    test -->|"慢候选或证据不足"| keep --> watch
    watch -.->|"周期复评或负载变化"| shape
```

一轮常规试探最多四对。令 $a_j$ 为当前实现耗时，$b_j$ 为候选耗时，三项同时成立时改选。

```math
\#\{j:b_j<a_j\}\ge 3,\qquad
\operatorname{median}_j\!\left(\frac{b_j}{a_j}\right)\le 0.98,\qquad
\sum_j b_j<\sum_j a_j
```

单设备 eager 可复用相近序列长度的实测结果。`training_report(optimizer)` 查看选路记录，`nn.compile_training` 支持符合条件的 M5 BF16 前馈图内选路。

### 异构派发与梯度归并

```mermaid
sequenceDiagram
    participant R as rank 0
    participant H as 各主机代表
    participant W as CPU 和 GPU 工作者
    loop 每个全局批次
        R->>W: 确认各设备的不重叠样本区间
        Note over W: 各设备并行处理微批
        W->>H: 提交本地梯度
        H->>R: 组内汇总后上传梯度
        Note over R: FP32 加权归并并更新一次
        R->>H: 分发参数与缓冲区
        H->>W: 组内分发
        W-->>R: 应用确认与实测反馈
    end
```

设备速率 $r_i$ 由实测样本数除以前反向时间并平滑得到。常规分配按速率比例和最大余数取整。上行感知调度寻找能缩短最迟梯度到达时间的分片方案。

```math
\min_{\mathbf n}\ \max_i\left(\frac{n_i}{r_i}+d_{h(i)}\right)
\quad\text{s.t.}\quad \sum_i n_i=B,\quad n_i\in\mathbb Z,\quad n_i\ge \ell_i
```

$B$ 是全局批量，$d_{h(i)}$ 是设备所在主机组的上行延迟，$\ell_i$ 是分片下限。各设备返回分片平均梯度 $g_i$，以样本数 $n_i$ 加权。

```math
g=\frac{\sum_i n_i g_i}{\sum_i n_i}
```

### 集群通信

```mermaid
flowchart TD
    shared["组内共享内存<br/>主机代表跨机收发"]
    choice{"格式能力与实测成本"}
    raw["原始 FP32 帧"]
    encoded["梯度无损压缩<br/>权重无损差分"]
    ack["接收端校验、应用并回执"]

    shared --> choice
    choice -->|"默认或压缩成本较高"| raw --> ack
    choice -->|"协商通过且预计省时"| encoded --> ack
    ack -.->|"更新链路估计与权重参考帧"| choice
```

图示为协商通过的分组路径。TCPStore 承载跨机交换。权重差分基于已确认帧，周期性发送原始帧以刷新估计。作业也可显式启用 BF16 梯度或带误差反馈的 INT8 权重，具体取决于各进程的能力。

## 快速运行

基础包需要 Python 3.10+，可独立输出设备报告。训练使用 PyTorch 2.7+。NVIDIA 训练需要兼容的驱动和 CUDA 版 PyTorch，构建可选内核时才需要匹配的 CUDA Toolkit 与编译器。

```sh
python -m pip install .
python -m forest_p
python -m pip install ".[torch]"
python benchmarks/train.py prepare --data .training/tiny-shakespeare.txt
python benchmarks/train.py smoke --data .training/tiny-shakespeare.txt
```

## 验证与性能对照

| 对照任务 | 入口 |
| --- | --- |
| 单设备原生 PyTorch／forest-p 与 NVIDIA 厂商方案 | `benchmarks/train.py compare` |
| 变长训练的动态／固定派发 | `benchmarks/compare_orchestration.py --variable-length` |
| 同一模型的单设备／同机异构／跨机 | `benchmarks/hybrid_decoder_scaling.py --mode cluster` |
| 多卡 DDP／DeepSpeed ZeRO-2 | `benchmarks/compare_distributed.py` |

对照固定模型、初始状态、批次与精度，比较**整段吞吐**和**达到同等验证损失的耗时**。集群已实测 Mac＋Ubuntu 和 Mac＋Windows 双机，三逻辑节点已在同机验证。Linux CUDA、同机多张 NVIDIA 卡、三台实体机联训及厂商方案速度对照待实测。
