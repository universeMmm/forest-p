# forest-p

面向 PyTorch 模型训练的 Python 加速框架。启动时自动选择设备，训练中学习算子路径，集群中按设备速度和网络状况动态分配样本。

## 目录结构

```text
forest-p/
├── python/forest_p/  Python 训练包
│   ├── nn.py         PyTorch 算子接入
│   ├── cluster.py    节点会合与设备登记
│   └── hybrid.py     样本动态派发、梯度归并与权重同步
├── csrc/             CUDA 算子与原生编解码扩展
├── benchmarks/       训练示例与性能对照
├── src/              Rust CPU／Metal 作业执行器
├── cluster/          Rust 多节点执行与 gRPC 协议
├── examples/         Rust 示例
├── assets/readme/    架构图与算法图
├── pyproject.toml    Python 包配置
├── setup.py          可选原生扩展构建
└── Cargo.toml        Rust 实现的构建配置
```

## 架构一览

![系统架构图。启动探测后，单设备执行在线算子选路，异构集群动态分片并同步训练](assets/readme/architecture.png)

| 计算路径 | 算子实现 | 已验证环境 |
| --- | --- | --- |
| Apple MPS / Metal | 残差 RMSNorm。M5 特化覆盖前馈、注意力、QKV 反向、RMSNorm 与词嵌入 | macOS M5 单卡、编译训练和同机 CPU＋GPU |
| NVIDIA CUDA | 原生 CUDA PyTorch。可选扩展提供融合残差 RMSNorm | Windows 11＋RTX 4080 单卡 FP32／BF16 |
| CPU | 原生 PyTorch 算子，可参与异构训练 | macOS 与 Ubuntu x86-64 |

`forest_p.device` 返回自动选择的设备，`forest_p.environment` 提供探测结果。已经放置的张量在原设备执行，不满足融合条件时回退到原生实现。标准数据并行可走独立的 `distributed_session`（DDP／NCCL 或 Gloo）。仓库中的 Rust 矩阵与向量执行器单独构建。

## 算法设计

### 在线算子编排

![在线算子编排。候选至少赢三对，配对耗时比的中位数不超过 0.98，且配对总耗时更短时改选。复用选路后根据负载变化复评](assets/readme/operator-routing.png)

一轮常规试探最多四对。图中 `a_j` 为当前实现耗时，`b_j` 为候选耗时，三项同时成立时改选。

单设备 eager 可复用相近序列长度的实测结果。`training_report(optimizer)` 查看选路记录，`nn.compile_training` 支持符合条件的 M5 BF16 前馈图内选路。

### 异构派发与梯度归并

![异构训练时序图。各设备按分片计算，主机代表汇总梯度，rank 0 按样本数加权归并并更新模型。图含最迟梯度到达时间目标和全局梯度公式](assets/readme/hybrid-training.png)

设备速率 `r_i` 由实测样本数除以前反向时间并平滑得到。常规分配按速率比例和最大余数取整。上行感知调度寻找能缩短最迟梯度到达时间的分片方案。

图中 `B` 是全局批量，`d_{h(i)}` 是设备所在主机组的上行延迟，`ℓ_i` 是分片下限。各设备返回分片平均梯度 `g_i`，以样本数 `n_i` 加权。

### 集群通信

![集群通信流程图。按能力和实测成本选用原始 FP32 帧或无损压缩与差分，接收端校验、应用并回执](assets/readme/cluster-transport.png)

图示为协商通过的分组路径。TCPStore 承载跨机交换。权重差分基于已确认帧，周期性发送原始帧以刷新估计。作业也可显式启用 BF16 梯度或带误差反馈的 INT8 权重，具体取决于各进程的能力。

## 快速开始

### 安装与准备

从源码根目录安装。基础包需要 Python 3.10+，可用 `python -m pip install .` 独立安装并查看设备报告。以下单节点和多节点示例使用支持 `torch.distributed` 的 PyTorch 2.7+。NVIDIA 训练需要兼容的驱动和 CUDA 版 PyTorch，构建可选内核时才需要匹配的 CUDA Toolkit 与编译器。

```sh
python -m pip install ".[torch]"
python -m forest_p
```

在单节点主机或多节点的节点 0 准备示例语料。

```sh
python benchmarks/train.py prepare --data .training/tiny-shakespeare.txt
```

### 单节点

在一台主机上运行，启动器自动登记本机的 CPU 和 PyTorch 可用的 GPU。

```sh
python benchmarks/hybrid_decoder_scaling.py --mode cluster --num-nodes 1 --node-rank 0 --batch 16 --steps 3 --output .training/single-node.json
```

只验证自动选择的单个设备时，可运行 `python benchmarks/train.py smoke --data .training/tiny-shakespeare.txt`。

### 多节点

各主机需有不同的主机名，使用同一份源码，并分别从源码根目录启动一次。用节点 0 的局域网 IP 替换下面的 `192.168.1.10`，确保其他节点能访问节点 0 的 TCP `29500` 端口。

**节点 0**启动协调端并保存训练报告。

```sh
python benchmarks/hybrid_decoder_scaling.py --mode cluster --num-nodes 2 --node-rank 0 --master-addr 192.168.1.10 --master-port 29500 --store-prefix demo-01 --batch 16 --steps 3 --output .training/cluster-demo.json
```

**节点 1**启动。训练数据和初始权重由节点 0 同步。

```sh
python benchmarks/hybrid_decoder_scaling.py --mode cluster --num-nodes 2 --node-rank 1 --master-addr 192.168.1.10 --master-port 29500 --store-prefix demo-01 --batch 16 --steps 3
```

扩到三台时，三端均设置 `--num-nodes 3`，节点编号用 `0`、`1`、`2`。同一作业保持地址、端口、批量、步数和 `--store-prefix` 一致。每次重跑使用新的作业前缀和输出路径。单节点和多节点报告均可通过 `workers` 查看各节点、设备和实际样本数，通过 `history[].allocations` 查看每步分片。

接入自定义训练时，每台主机以相同拓扑参数调用 `forest_p.cluster.launch`。各工作进程通过 `ctx.trainer` 建立训练器，调用 `step` 处理全局批次中分到的样本。

## 验证与性能对照

![Apple M5 单卡配对实测。原生 PyTorch 和 forest-p 的稳态吞吐分别为 14,297 和 17,099 token/s。完成 400 步分别用时 95.22 和 88.46 秒。达到验证损失 2.40 分别用时 150.13 和 139.98 秒](assets/readme/m5-training-benchmark.png)

这组历史实测使用 forest-p 0.4.0、Apple M5 单卡和 8 层 TinyDecoder（2,550 万参数）。两组使用同一份 Tiny Shakespeare 数据、FP32、PyTorch 2.15.0、`torch.compile` 和融合 AdamW。柱高为 6 个随机种子的中位数，百分比根据同种子结果配对计算。可用 `benchmarks/train.py compare --workload medium` 在当前环境复测。

集群已实测 Mac＋Ubuntu 和 Mac＋Windows 双机，三逻辑节点已在同机验证。Linux CUDA、同机多张 NVIDIA 卡、三台实体机联训及厂商方案速度对照待实测。
