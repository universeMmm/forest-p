# forest-p

forest-p 是一个面向模型训练的 Python 加速框架。它通过 PyTorch 接入 Transformer、前馈网络和分类模型等训练任务，在单设备上融合算子并根据实际训练耗时选路，在多设备上按计算速度和链路状况动态分配样本。模型仍使用 PyTorch 的张量、自动求导和优化器。

框架在启动时探测设备，默认根据训练反馈自动编排。CPU、Apple Silicon 的 MPS GPU 和 NVIDIA CUDA GPU 可以各自训练，也可以在同一个作业内协同训练。实际收益取决于算子覆盖、模型计算量和每步同步开销。

## 架构

```mermaid
flowchart TD
    Python["Python 模型与训练循环"] --> Probe["启动探测与设备选择"]
    Probe --> Single["单设备训练"]
    Probe --> Hybrid["异构集群训练"]
    Single --> Ops["算子接口与在线选路"]
    Hybrid --> Scheduler["集群设备登记与样本派发"]
    Scheduler --> Replicas["各设备按分片执行前向和反向"]
    Replicas --> Ops
    Ops --> Kernels["PyTorch 原生、Metal 或 CUDA 实现"]
    Replicas --> Reduce["按样本数归并梯度"]
    Reduce --> Update["rank 0 更新并同步权重"]
    Update -->|"已确认的计算与通信观测"| Scheduler
```

| 层 | 职责 | 主要源码 |
| --- | --- | --- |
| 运行时 | 探测硬件、驱动和可用的 PyTorch 后端，选择默认设备 | `python/forest_p/_detect.py` |
| 算子与内核 | 提供可按层接入的 PyTorch 接口，按设备、形状、精度和求导条件选择实现 | `python/forest_p/nn.py`、`_torch_ops.py`、`csrc/` |
| 在线算子编排 | 采集真实训练步耗时，在合资格的实现之间试探、保留选择和复评 | `_automatic_training.py`、`_orchestration.py`、`_compiled_ffn.py` |
| 异构训练 | 登记设备、切分全局批次、归并梯度并同步模型副本 | `cluster.py`、`hybrid.py`、`_uplink_dispatch.py` |
| 集群通信 | 管理能力协商、主机内共享内存、组间报文、压缩和应用确认 | `_host_*`、`_wide_gradient.py`、`_block_weight_link.py` |

`forest_p.distributed.distributed_session` 提供独立的 PyTorch DDP 入口。每个进程按本地 rank 绑定设备，使用 NCCL 或具备所需能力的 Gloo 构建完成同步。异构入口 `forest_p.cluster.launch` 使用 TCPStore 和自己的梯度归并协议，允许 CPU、MPS 和 CUDA 设备在同一步处理不同数量的样本。

仓库的 `src/` 和 `cluster/` 另有一套独立构建的 Rust 矩阵与向量作业执行器。它通过 Tokio 异步提交作业，按依赖将分块派发给 Rayon CPU 线程池或 Metal 后端，并提供基于 gRPC 的跨节点执行。Python 模型训练由 PyTorch 运行。

## 算法设计

### 设备发现与算子融合

首次 `import forest_p` 时，框架分别探测系统硬件、NVIDIA 驱动、CUDA Toolkit 和可用的 PyTorch 后端，在进程内复用探测结果。默认设备优先级为 **CUDA → MPS → CPU**。`forest_p.device` 返回默认设备，`forest_p.environment` 提供启动报告。内置训练入口默认使用选定设备，已有张量在其所在设备上执行。

| 设备 | 计算路径 |
| --- | --- |
| CPU | 使用原生 PyTorch 算子，可参与异构训练 |
| Apple GPU | 通过 PyTorch MPS 执行。支持的输入使用 Metal 内核，首次使用时编译并缓存。M5 提供额外的训练特化 |
| NVIDIA GPU | 由 CUDA 版 PyTorch 执行。加载匹配的 forest-p 扩展后，符合条件的残差 RMSNorm 使用输入设备的当前 CUDA 流 |

融合实现针对特定计算和访存开销。残差 RMSNorm 在同一条路径计算残差和与归一化输出，反向合并两个输出对输入的梯度贡献。M5 前馈内核将矩阵乘法与 GELU 或其导数融合，QKV 投影反向合并部分矩阵计算，因果注意力使用分块的掩码和归约。独立 RMSNorm 与词嵌入也有针对特定形状的 M5 实现。模型通过 forest-p 提供的函数或模块接入这些计算，超出融合内核支持范围的输入沿用同设备的 PyTorch 实现。

`forest_p.optim.adamw` 可为符合条件的 M5 FP32 参数组选用融合 AdamW，保留 PyTorch 的参数组、学习率调度和检查点接口。

### 自学习算子编排

编排器从真实训练中学习当前负载下的算子选择。状态保存在当前进程的训练会话里，按设备、算子工作负载、形状和精度匹配，并检查实际调用结构和求导条件。

1. **试探。** 每次只改变一类算子的实现。相邻训练步交替执行当前路径和候选路径，比较两种顺序的耗时。每一步仍消费正常的批次，执行原本的参数更新。设备事件可用时，用首轮设备计时与后续暖态结果尽早排除明显较慢的候选。
2. **改选。** 一轮常规试探最多四对有效观测。候选至少赢三对、配对耗时比的中位数不高于 0.98，且配对总耗时更短时才改选。单设备 eager 训练可在其余算子路径和训练条件相符时，借用相近序列长度的近期直接测量，并保留对当前形状的复评。
3. **复评。** 选择稳定后延长试探间隔。持续的耗时变化、算子调用结构变化或梯度布局变化可以提前触发复评，使训练适应变长批次和计算负载变化。

单设备训练通过标准 PyTorch 优化器的更新边界采集观测，`forest_p.training_report(optimizer)` 可查看该会话的结果。异构训练中，支持选路的 GPU 工作者在本地测量前反向，并在本轮权重应用成功后提交观测。普通 `torch.compile` 在支持相应守卫的 PyTorch 版本上可以编译不同路由。显式的 `forest_p.nn.compile_training` 还为符合条件的 M5 BF16 GELU 前馈层提供编译图内的运行时选路。

### 异构数据并行与动态派发

每台参与主机启动时登记 CPU 和 PyTorch 可见的 GPU。成员确认同一份设备清单后，各设备进程持有完整模型副本。每一步将同一个全局批次划分为互不重叠的样本区间，并按各设备的微批上限执行前向和反向。所有设备按相同顺序理解全局批次，损失回调返回分片内的均值。依赖整批统计量的算子或损失需要由模型提供跨分片归并逻辑。

若设备 `i` 处理 `nᵢ` 个样本、产生分片平均梯度 `gᵢ`，全局梯度为 `Σ(nᵢ × gᵢ) / Σnᵢ`，以 FP32 归并。全局 rank 0 每步执行一次优化器更新，再分发模型参数和注册缓冲区。各设备应用并确认本轮状态后进入下一步。设备前反向可以并发执行，优化器更新以全局训练步为边界同步提交。

下一批的样本份额来自已完成训练步的测量。

- **计算感知。** 以样本数除以前反向耗时估算设备速率，结合近期观测更新速率，再按比例和最大余数法得到整数份额。批量足够时为每个设备保留一个样本以继续测量。样本少于设备数时轮换分配，未分到样本的设备仍参与同步。
- **通信感知。** 在符合布局与协议条件的作业中，同时使用已确认的梯度上传与权重应用观测，估计端到端等待。派发器以 `样本数 / 设备速率 + 所在主机组的上行延迟` 估计各分片到达时间，通过二分搜索寻找能容纳全局批次的较短时限，再按各分片的样本下限与时限容量分配整数份额。预期收益达到阈值才替换原计划，确认链路恢复后重新调整份额。
- **微批感知。** 在支持的 M5 拓扑和形状下，结合序列长度与实测过的微批宽度微调分片。调整受微批上限和预计最晚到达时间约束。

### 分组同步与传输选择

同机进程在能力协商通过后通过共享内存交换数据。主机内先汇总梯度，再由代表上传，同一主机只由代表接收权重并在组内分发。TCPStore 用于作业会合、交换控制信息和跨机传输。部分大帧路径可并发读取、解码或分块归并。

- **梯度上行。** 默认精确传输 FP32。满足梯度布局、报文大小和运行时能力条件时，可拆分浮点指数位以提高 Zstd 的压缩效率。支持的大梯度路径按块收发，并在归并前校验恢复结果。
- **权重下行。** 支持的链路可将新权重编码成相对已确认前一帧的无损差分。选择时同时考虑实际读写速率、压缩大小和编解码开销。接收端校验前驱与还原数据，发送端根据全员应用确认提交新的参考帧。策略会定期传输全量权重以刷新链路估计。
- **近似传输。** BF16 梯度和带误差反馈的 INT8 权重是显式选项，需要所有进程启用并满足对应路径条件。两种方式都可能改变训练数值。

## 安装与接入

基础包支持 Python 3.10+，可在 macOS、Linux 和 Windows 上独立安装并输出设备报告。张量和模型训练接口使用 PyTorch 2.7+。

```sh
python -m pip install .
python -m forest_p
```

训练时可复用已有的 PyTorch，或通过 `python -m pip install ".[torch]"` 安装可选依赖。NVIDIA GPU 训练需要兼容的驱动和 CUDA 版 PyTorch。编译 forest-p 的可选 CUDA 内核时，还需要匹配的 CUDA Toolkit 和 C++ 编译器。

构建 CUDA 内核前安装 `setuptools>=68` 和 `wheel`，然后在 Linux shell 设置 `FOREST_P_BUILD_CUDA=1`，或在已配置 MSVC x64 的 Windows 开发者 PowerShell 设置 `$env:FOREST_P_BUILD_CUDA = "1"`，再执行 `python -m pip install --no-build-isolation --no-deps .`。

### 单设备训练

示例使用自动发现的设备，调用残差归一化并完成一次参数更新。

```python
import forest_p
import torch
from forest_p.nn import ResidualRMSNorm

device = forest_p.device
norm = ResidualRMSNorm(256).to(device)
optimizer = torch.optim.SGD(norm.parameters(), lr=0.01)

x = torch.randn(2, 128, 256, device=device)
residual = torch.randn_like(x)
optimizer.zero_grad(set_to_none=True)
normalized, _ = norm(x, residual)
loss = normalized.square().mean()
loss.backward()
optimizer.step()
print(device, float(loss.detach()))
```

### CPU 与 GPU 协同训练

以下脚本默认在单台主机启动。多机运行时，在每台主机使用同一份脚本，分别设置从零开始的 `NODE_RANK`，并共享 `NUM_NODES`、可达的 `MASTER_ADDR`、`MASTER_PORT` 和本次作业独有的 `RUN_ID`。每个进程都能按相同顺序访问全局批次，损失函数只计算分给本设备的区间。

```python
import os

import torch
from forest_p.cluster import launch


def train(ctx):
    model = torch.nn.Linear(8, 1).to(ctx.device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01) if ctx.rank == 0 else None
    trainer = ctx.trainer(model, optimizer)
    generator = torch.Generator().manual_seed(17)
    try:
        for _ in range(10):
            x = torch.randn(64, 8, generator=generator)
            y = x.sum(dim=1, keepdim=True)

            def loss(start, stop):
                output = model(x[start:stop].to(ctx.device))
                return (output - y[start:stop].to(ctx.device)).square().mean()

            result = trainer.step(len(x), loss)
            if ctx.rank == 0:
                print(result["allocations"], result["loss"])
    finally:
        trainer.close()


if __name__ == "__main__":
    port = os.getenv("MASTER_PORT")
    launch(
        train,
        node_rank=int(os.getenv("NODE_RANK", "0")),
        num_nodes=int(os.getenv("NUM_NODES", "1")),
        master_addr=os.getenv("MASTER_ADDR"),
        master_port=int(port) if port else None,
        prefix=os.getenv("RUN_ID", "linear-example"),
    )
```

## 验证与性能对照

| 环境 | 已验证的训练路径 |
| --- | --- |
| Apple M5 与 macOS | MPS 单卡、CPU、编译训练及检查点恢复。MPS 已覆盖变长语言模型训练、算子选路和同机异构分片 |
| Windows 11 与 RTX 4080 | 单卡 FP32／BF16、CUDA 残差归一化、检查点恢复，以及与 Mac 的双机 CPU＋GPU 同步训练 |
| Ubuntu x86-64 | CPU 训练、无 PyTorch 的设备探测，以及与 Mac 的 M5 GPU 和 CPU 共同训练 |
| 三逻辑节点 | 已在同一台 M5 上以多个进程验证设备登记、动态分片和同步 |

Linux CUDA、同机多张 NVIDIA GPU、三台实体主机联训，以及主流 CUDA 加速方案的实机速度对照仍待验收。不同模型宽度、序列长度和网络条件会改变收益。跨机训练尤其需要同时计入梯度上传、权重下发和应用确认。

```sh
python benchmarks/train.py prepare --data .training/tiny-shakespeare.txt
python benchmarks/train.py compare --data .training/tiny-shakespeare.txt --engines eager --pairs 2 --quick --output .training/quick-compare
```

`benchmarks/train.py` 在相同模型、初始参数、批次和精度下配对比较原生 PyTorch 与 forest-p，支持 eager、编译及 NVIDIA 单卡厂商方案对照。`benchmarks/compare_orchestration.py` 的 `--variable-length` 模式比较变长 TinyDecoder 的动态与固定算子派发。`benchmarks/hybrid_decoder_scaling.py` 比较相同全局批次下的单设备、同机异构和跨机训练。`benchmarks/compare_distributed.py` 提供 PyTorch DDP 和 DeepSpeed ZeRO-2 的对照入口。`benchmarks/classification.py` 覆盖线性分类器和残差 MLP。

训练加速以整段吞吐和达到同等验证损失的耗时衡量。稳态算子提速、设备计算时间、通信时间和处理样本数用于解释端到端变化。CPU 的开关对照均使用原生 PyTorch，可用来观察运行波动。集群强扩展比较固定同一份初始状态、数据与全局批次，并计入每步同步。
