# forest-p

面向 PyTorch 模型训练的 Python 加速框架。启动时自动选择设备，训练中学习算子路径，集群中按设备速度和网络状况动态分配样本。

## 目录结构

```text
forest-p/
├── python/forest_p/  Python 训练包
│   ├── nn.py         PyTorch 算子接入
│   ├── cluster.py    节点配置、会合与设备登记
│   └── hybrid.py     样本动态派发、梯度归并与权重同步
├── csrc/             CUDA 算子与原生编解码扩展
├── benchmarks/       训练示例与性能对照
├── src/              Rust CPU／Metal 作业执行器
├── cluster/          Rust 多节点执行与 gRPC 协议
├── examples/         Rust 示例与 Python 集群配置
│   └── cluster.json  单节点和多节点共用的配置模板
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

遇到 TorchDynamo 图中断时，M5 BF16 前馈会走普通编译路径，并在后续前向重新尝试全图捕获。重试间隔最多为 32 次优化器更新，或在 1 秒后到期，以先达到的条件为准。发生回退的更新会跳过选路计时。[编译选路实现](python/forest_p/_compiled_ffn.py)

### 异构派发与梯度归并

![异构训练时序图。各设备按分片计算，主机代表汇总梯度，rank 0 按样本数加权归并并更新模型。图含最迟梯度到达时间目标和全局梯度公式](assets/readme/hybrid-training.png)

设备速率 `r_i` 由实测样本数除以前反向时间并平滑得到。常规分配按速率比例和最大余数取整。上行感知调度寻找能缩短最迟梯度到达时间的分片方案。

图中 `B` 是全局批量，`d_{h(i)}` 是设备所在主机组的上行延迟，`ℓ_i` 是分片下限。各设备返回分片平均梯度 `g_i`，以样本数 `n_i` 加权。

### 集群通信

![集群通信流程图。按能力和实测成本选用原始 FP32 帧或无损压缩与差分，接收端校验、应用并回执](assets/readme/cluster-transport.png)

图示为协商通过的分组路径。TCPStore 承载跨机交换。权重差分基于已确认帧，周期性发送原始帧以刷新估计。作业也可显式启用 BF16 梯度或带误差反馈的 INT8 权重，具体取决于各进程的能力。

### 作业恢复与训练报告

Rust 集群在有并发上限的后台任务中准备作业、编码分片和读取已签名的检查点。`forest-submit` 的 `--status` 只读取已发布的状态，`--explain` 为整份图报告复用同一份工作节点探测结果。若在入场期间取消作业，调度器先恢复检查点，再持久化租约撤销。[图状态查询](cluster/src/graph.rs) · [调度器](cluster/src/scheduler.rs)

分布式训练在写入检查点前拒绝非有限验证损失，并在进入 ZeRO-2 初始化前协调各进程的 DeepSpeed 可用性检查。单机对照按配置记录失败，保留其他已完成的结果，并以原子方式发布 JSON 报告。[分布式训练](benchmarks/distributed_train.py) · [单机对照](benchmarks/train.py)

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

`examples/cluster.json` 的 `nodes` 默认只有一个条目，启动器会在本机登记 CPU 和 PyTorch 可用的 GPU。

```sh
python benchmarks/hybrid_decoder_scaling.py --config examples/cluster.json
```

只验证自动选择的单个设备时，可运行 `python benchmarks/train.py smoke --data .training/tiny-shakespeare.txt`。

### Windows 单机训练

**CPU 与 NVIDIA GPU 协同训练**时，可以分别设置两个进程的 PyTorch 算子内线程数。历史版本在 i7-13700KF 和 RTX 4080 上运行 TinyDecoder，CPU 进程用 12 个线程、CUDA 进程用 4 个主机线程，相比两进程各用 16 个线程，全局批量 64 和 512 的配对吞吐分别提高 9.53% 和 8.90%。每档各测 4 个种子、每次 8 步。当前版本的 Windows 吞吐待复测，其他机器可按实际核心数调整。

准备好语料后，在 PowerShell 中用同一份输入和初始权重分别测量线程调整和批量梯度上传。每次复测使用新目录。

```powershell
$dir = ".training/win-" + [guid]::NewGuid().ToString("N")
$job = @("--batch", "64", "--steps", "8", "--seed", "4801", "--fixture", "$dir/input.pt")
python benchmarks/hybrid_decoder_scaling.py @job --make-fixture
$pair = @("--mode", "cluster", "--expect-devices", "cuda,cpu", "--microbatches", "32,8")
python benchmarks/hybrid_decoder_scaling.py @job @pair --cpu-threads 16 --output "$dir/base.json"
python benchmarks/hybrid_decoder_scaling.py @job @pair --cpu-threads 12 --cuda-host-threads 4 --output "$dir/split.json"
python benchmarks/hybrid_decoder_scaling.py @job @pair --cpu-threads 12 --cuda-host-threads 4 --cuda-bulk-gradients --output "$dir/bulk.json"
```

对照报告中的 `fixture_identity`、`cpu_threads_by_rank`、`tokens_per_second` 和 `validation.loss`。线程数按 CUDA、CPU 的顺序排列。接入自己的训练任务时，可向 `cluster.launch` 传入 `cpu_thread_budget=12, cuda_host_thread_budget=4`。这两个参数是上限，启动器会保留已有的线程环境配置。

同机 CUDA 主进程和 CPU 进程协商好共享内存后，可以直接读取对方的梯度和权重。可选的 `ctx.trainer(..., cuda_bulk_gradients=True)` 将符合条件的 FP32 AdamW 梯度合并上传，再拆到独立显存。该路径需要额外的临时显存。算子缺失、梯度不齐或临时分配失败时，训练器回到逐参数上传。用 `cuda_bulk_gradient_steps` 核对实际使用批量上传的步数。`workers[].cuda_memory` 记录每个 CUDA 进程的 PyTorch 显存分配和保留量，包括训练前的基线、训练峰值及增量。[启动器](python/forest_p/cluster.py) · [梯度归并](python/forest_p/hybrid.py)

**单卡训练**可用 `python benchmarks/train.py smoke --device cuda --precision bf16 --data .training/tiny-shakespeare.txt` 检查训练和恢复。固定长度输入只收集抽中的行，CUDA 在当前流上提交非阻塞传输。BF16 验证在一轮内复用权重转换，更新模型前退出该轮自动混合精度上下文。[单卡训练与验证](benchmarks/tiny_decoder.py)

### 多节点

在同一份配置里填入各主机的名称。节点数量由 `nodes` 的条目数决定，列表顺序对应从 0 开始的节点编号。每台主机可用 `python -c "import socket; print(socket.gethostname())"` 查询自己的名称。

例如，将 `nodes` 改为 `["macbook", "ubuntu"]`，在配置顶层设置 `"master_addr": "192.168.1.10"` 和 `"master_port": 29500`。地址用第一台主机的实际局域网 IP，端口需能被其他主机访问。各台主机使用同一份源码和配置，从源码根目录分别运行：

```sh
python benchmarks/hybrid_decoder_scaling.py --config examples/cluster.json
```

启动器按本机主机名确定节点编号。节点 0 同步训练数据与初始权重，并按 `benchmark.output` 写入报告。每次重跑更新 `prefix` 和输出路径。

单节点和多节点报告均可通过 `workers` 查看各节点、设备和实际样本数，通过 `history[].allocations` 查看每步分片。

接入自定义训练时，从 `forest_p.cluster` 导入 `launch` 和 `load_cluster_config`，用 `launch(train, **load_cluster_config("examples/cluster.json").launch_kwargs())` 启动。各工作进程通过 `ctx.trainer` 建立训练器，调用 `step` 处理分到的样本。

## 验证与性能对照

![Apple M5 单卡配对实测。原生 PyTorch 和 forest-p 的稳态吞吐分别为 14,297 和 17,099 token/s。完成 400 步分别用时 95.22 和 88.46 秒。达到验证损失 2.40 分别用时 150.13 和 139.98 秒](assets/readme/m5-training-benchmark.png)

这组历史实测使用 forest-p 0.4.0、Apple M5 单卡和 8 层 TinyDecoder（2,550 万参数）。两组使用同一份 Tiny Shakespeare 数据、FP32、PyTorch 2.15.0、`torch.compile` 和融合 AdamW。柱高为 6 个随机种子的中位数，百分比根据同种子结果配对计算。可用 `benchmarks/train.py compare --workload medium` 在当前环境复测。

集群已实测 Mac＋Ubuntu 和 Mac＋Windows 双机，三逻辑节点已在同机验证。Linux CUDA、同机多张 NVIDIA 卡、三台实体机联训及厂商方案速度对照待实测。

### 本机微基准

| 场景 | 指标 | 优化前 | 优化后 |
| --- | --- | ---: | ---: |
| `forest-submit --status` 查询含 8 MiB 输入的未提交图 | CLI 端到端耗时中位数 | 3.11 秒 | 79 毫秒 |
| 8 MiB 作业与 2 MiB 检查点，真实工作节点回环传输 | 最长 Tokio 轮询的中位数 | 53.3 毫秒 | 32 微秒 |
| Apple M5，默认 Inductor，单层 BF16 前馈持续触发图中断 | 含 SGD 更新的训练步耗时中位数 | 58 毫秒 | 3.4 毫秒 |

CLI 基准使用同一份图 JSON 交错运行两版，各测 5 次，返回内容一致。分片基准在回环中传输 15 个分片，校验返回的授权和检查点，端到端中位数约为 442 毫秒和 436 毫秒，两组耗时区间有重叠。M5 用例在模型切回可捕获分支后，同一输入于第 13 次更新恢复 Metal。[提交命令](cluster/src/bin/forest-submit.rs) · [分片传输](cluster/src/transport.rs) · [编译回退](python/forest_p/_compiled_ffn.py)
