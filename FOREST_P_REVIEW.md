# forest-p 竞争分析与改进路线

2026-12-15 · 本地 Python 训练包、可选原生内核、训练基准及独立 Rust 执行器

**建议先服务已有 PyTorch 脚本、手边有 Mac 或混合工作站的小团队。** 用户最关心的问题是，给定模型、精度、训练预算和网络，选哪些设备、走哪条执行路径，才能更早达到同一验证目标？有时答案是只用一张卡。

近期证据最充分的是 M5 上部分 PyTorch 任务的加速。长期值得投入的是跨设备选择真正省时间的组合。低带宽微调值得试验，暂时不宜承诺性能。近期可以暂缓追求通用 CUDA 内核覆盖、大集群调度平台和 Rust 执行器与训练主线的全面整合。

**证据边界**　当前目录没有 Git 元数据，历史记录跨多个源码快照。下文速度来自本地既有测量，本次复现的是 CPU 上的训练语义与传输大小。没有重跑 GPU、物理多机或付费云性能对照。外部资料用于确认能力和目标用户，不构成速度排名。

## 1　哪些能力已经同质化

| 用户需求 | 已有开源方案 | forest-p 的机会与差距 |
| --- | --- | --- |
| 少改代码即可训练 | [Accelerate](https://huggingface.co/docs/accelerate/en/quicktour) 的 prepare 处理模型、优化器、数据加载器、调度器和设备放置。[PyTorch MPS](https://developer.apple.com/metal/pytorch/) 已支持 Mac GPU。 | 设备发现和 DDP 包装同质化高。当前自动选择主要看可用性，示例还要改模型。可以让原有脚本先得到性能和兼容性诊断。 |
| 加速 Transformer | [torch.compile](https://docs.pytorch.org/docs/2.15/generated/torch.compile.html) 在支持的平台可调优矩阵乘。[Liger Kernel](https://github.com/linkedin/Liger-Kernel) 有按模型接入的 RMSNorm、RoPE、SwiGLU、融合交叉熵等。 | 单个融合算子容易被替换。值得保留的是按真实训练步测量、梯度需求变化后复评和原生回退。还需证明在线策略比相同内核固定派发更划算。 |
| 在 Mac 上微调现成模型 | [MLX LM](https://github.com/ml-explore/mlx-lm) 支持低秩、全量、量化模型微调及分布式微调。 | 对从零开始的 Mac 用户，模型覆盖和完整示例很重要。forest-p 更合适的切入点是保留原有 PyTorch 工程、参数、优化器和检查点。 |
| 同类多卡与大模型容量 | [PyTorch DDP](https://docs.pytorch.org/docs/2.15/notes/ddp.html) 按桶异步归约梯度。[DeepSpeed ZeRO](https://deepspeed.readthedocs.io/en/latest/zero3.html) 逐级分片优化器状态、梯度及参数，并可卸载。 | HybridTrainer 使用完整副本，根进程集中更新。增加机器不能自动合并显存。已有[标准 DDP 入口](python/forest_p/distributed.py#L26)和[ZeRO-2 基准](benchmarks/distributed_train.py#L255)，不代表混训获得参数分片能力。同构集群优先复用成熟后端。 |
| 异构硬件共同训练 | 实验性 [torch-tbccl](https://github.com/tensorsofthewall/torch-tbccl) 支持 Linux CUDA 与 Mac MPS 混合通信并提供 DDP 示例。[Cannikin](https://github.com/chengyinie/hetero_adaptdl) 有异构自适应批量实现。[动态批量研究](https://arxiv.org/abs/2305.12213) 已描述吞吐比例分配和加权梯度。 | 混合通信、按速度分批分别已有先例。可验证的差异在于把设备参与、根节点、算子、网络和训练预算放在一起决策，主动放弃拖慢作业的设备。 |
| 故障后继续训练 | [torchft](https://github.com/meta-pytorch/torchft) 有逐步健康协调和容错 DDP 等机制。 | Python 混训已有错误传播和清理，但[失败会终止会话](python/forest_p/hybrid.py#L690)。应补训练状态、数据游标、随机数状态与重启流程。独立 Rust 作业的恢复能力不能直接记作 Python 混训的能力。 |

**商业产品要分两层比较。** 加速库比较同等工作量的速度和接入成本，托管平台比较部署、诊断、容错及交付体验。两类能力可以叠加。

| 商业体系 | 已提供的能力 | 值得借鉴的部分 |
| --- | --- | --- |
| 阿里云 PAI | [TorchAcc](https://help.aliyun.com/zh/pai/torch-accelerator/) 提供图优化、分布式优化。[DLC](https://help.aliyun.com/zh/pai/what-is-dlc) 提供训练前检查、AIMaster、EasyCKPT 和节点自愈。 | 让用户启动前知道环境能否运行，失败后知道哪一步已提交、从哪里继续。 |
| AWS SageMaker AI | [SMDDP](https://docs.aws.amazon.com/sagemaker/latest/dg/data-parallel.html) 优化 AWS 基础设施上的 AllReduce 和 AllGather。[检查点服务](https://docs.aws.amazon.com/sagemaker/latest/dg/model-checkpoints.html) 在本地与 S3 间同步训练状态文件。 | 为具体硬件、网络给出支持范围，向单机和双机提供统一的检查点入口。 |
| NVIDIA Run:ai | [分布式训练工作负载](https://docs.nvidia.com/run-ai/self-hosted/v3.0/documentation/workloads-in-nvidia-run-ai/using-training/distributed-training-models) 覆盖配额、成组调度和节点池选择。 | 可以在已有集群中承担单个作业内的运行时角色。近期不用投入整套配额、计费和集群管理系统。 |

如果考虑商业化，先验证实验室或小型算法团队是否愿为本地兼容性诊断、性能报告、失败续训和多机部署支持付费。试点记录首次跑通时间、每次实验节约的墙钟及失败重跑次数。这是待验证的需求假设，尚无客户访谈或付费数据。

## 2　哪些实测结果会改变产品优先级

以下实验的工作负载、版本与计时口径不同，不宜将百分比叠加。百分比沿用各实验按种子配对的结果，与两列中位数直接相除可能略有差别。

表中行号对应开发工作区的 `docs/measurements/training-acceptance.md`。历史测量原件未随源码包分发。当前版本的复核命令和配套记录见 [README 验收部分](README.md#验证与性能对照)。

| 历史实验 | 结果 | 对产品的含义 |
| --- | --- | --- |
| M5 八层、约 2,550 万参数，6 对种子（第 758 行），FP32 编译 | 稳态吞吐 +18.91%，400 步省时 7.00%，首次达到验证损失 2.40 的时间由 150.13 秒降到 139.98 秒，配对节省 **6.53%**。 | 首页优先展示达到相同质量用了多久，吞吐作为解释。 |
| M5 四层、变长、12 对种子各 384 步（第 243 行），FP32 eager | 在线相对调优原生 +70.33%，相对同内核固定派发仅 **+0.83%**，95% 区间 −1.63% 至 +3.71%。4,608 步中试探 370 步，0 次改选。 | 整体加速清楚，单独归因给在线策略的证据很弱。冻结与恢复梯度实验（第 350 行） 有真实排名反转，更适合验证动态策略。 |
| M5 严格 FP32 编译，4 对种子，预热 12 步后计 64 步（第 3590 行） | 四层比 PyTorch 慢 27.48%、比 MLX 慢 20.11%。八层分别快 5.37%、8.92%。另测 MLX 默认精度时，八层 forest-p 慢 31.69%，精度条件不同。 | 默认体验与等精度实验应分栏，短程结果不外推到长训。 |
| 四层编译消融（第 3605 行） | 固定融合比原生快 23.26%。当时在线比固定慢 39.27%。独立观察到一次试探触发约 608 ms 额外编译。已有预算候选短程改善、长程结果不一。 | 为短作业保留固定路径，能收回试探成本时再探索。 |
| Windows RTX 4080，6 对种子各 1,000 步（第 5 行） | 首轮 BF16 稳态 +10.01%，达标仅省 2.29%。FP32 稳态 −3.11%。 | CUDA 适合按场景给支持清单。[Linux CUDA、厂商速度及多卡](README.md#L140)仍需复测。 |
| 同机 CPU 参与，3 种子各 6 步（第 129 行） | 批量 512 时，RTX 4080 单卡 541.42 千 token/s，加入 CPU 后 94.94 千。M5 同批量为 106.60 → 107.89 千，批量 64 则为 87.92 → 58.07 千。 | 这是历史短跑，不能代表当前 Windows 版。它说明上线前需要设备组合对照。 |
| Mac 与 Ubuntu，Wi-Fi + SSH（第 4106 行） | Mac 担任根，加入 Ubuntu CPU 后，轻负载吞吐为 Mac GPU + CPU 的 0.301 倍，重负载为 1.199 倍。含启停速度比分别为 0.535、1.135。 | 每档两对种子。宽度、批量、步数同时变化，不能据此设通用批量阈值。 |
| 另一组大帧双机实验（第 5793 行） | 优化微批后，双机相对旧双机快 46.53%，但吞吐仍只有同配置 Mac 单机的 81.33%。 | 每次优化都保留最快可行单机对照。内部迭代幅度和用户净收益要分别公布。 |

双机图按本地原始记录 `docs/measurements/ubuntu-m5-current-exact-strong-scaling.json.gz` 中各档有效 token 总数除以各次 job_tokens_s 得到秒数，再取几何平均。轻档宽 160、批量 192、长度 48、16 步，重档宽 128、批量 1,536、长度 48、48 步。以 Mac 为根，轻档总耗时约 3.86 → 7.22 秒，重档约 25.63 → 22.57 秒。重档赚到的约 3.06 秒，足以被额外几秒的现场校准抵消。

## 3　从实现出发，先改四件事

### 第一，保证每次更新正确

本次使用项目自带的 PyTorch 2.15.0，一个进程内用两个线程模拟两个 CPU rank，共享 HashStore，普通 FP32 路径、默认动态调度。复现脚本在附录。

**有限损失仍可能产生非法更新。** p 初始为 0，两个 rank 分别返回 p 和 sqrt(p)。上报 loss 为 0，SGD 后两个副本的 p 都成了 `-inf`。现有[损失检查](python/forest_p/hybrid.py#L1877)不能捕捉这一情形。[普通归并](python/forest_p/hybrid.py#L1971)和[分组归并](python/forest_p/hybrid.py#L2512)都会进入[根优化器更新](python/forest_p/hybrid.py#L1343)。建议在全局梯度归并、转换到参数精度后，更新前统一检查有限性。默认让所有 rank 收到一致错误，权重、优化器矩和已提交步号保持不变。若提供跳步模式，再明确可变缓冲区、数据游标和混合精度缩放状态的处理。

**按样本平均有明确边界。** 现有[微批](python/forest_p/hybrid.py#L1863)与[跨 rank](python/forest_p/hybrid.py#L2291)按样本数加权，符合[公开约定](python/forest_p/hybrid.py#L674)。两条样本有 1、9 个有效 token 时，局部 token 均值按样本平均得到 loss 2.5、参数 3.0。全局按有效 token 平均应为 3.7、3.8。建议保留现有契约，增加显式 `loss_sum, valid_count` 形式，按全局计数归一化一次，覆盖零有效 token、不均分片和梯度累积。[Accelerate 变长任务说明](https://huggingface.co/docs/accelerate/en/usage_guides/gradient_accumulation)可作参考。批内对比学习和全局 BatchNorm 另需跨分片实现。

### 第二，把设备发现和本次参与训练的设备分开

[设备登记](python/forest_p/_cluster_membership.py#L42)要求每台主机登记 CPU。[常规分配](python/forest_p/hybrid.py#L112)在样本够分时每个 rank 至少拿一个。[慢设备探测](python/forest_p/_slow_rank_probe.py#L169)依然保留一个样本。[上行感知调度](python/forest_p/_uplink_dispatch.py#L388)已预测最晚到达时间，并保留分片下限。**减少某个设备的样本，未必能省掉整份模型的同步等待。**

1. 先做离线建议器。复用同模型、精度、形状、设备、构建和链路的近期观测，比较单设备、同机混合、双机不同根位置。现场测量用可恢复快照，避免消耗正式样本或改变优化器状态。
2. 判断条件为 **剩余步数 × 每步可信节省 > 新增准备成本 + 重组成本 + 波动余量**。基于完整步墙钟估计，避免把已重叠阶段重复相加。证据不足时保留最快已知单机。
3. 仅获选进程进入同步组。第一版仅在启动时决策，后续在已提交检查点切换。允许显式固定设备，报告未选设备、预计节省、实测误差和回退原因。仅将慢设备的分片设为零仍可能需要等待其回执。
4. 给在线选路加同类预算。例如额外编译 608 ms，假设每步省 2 ms，需要约 304 步才能摊平。2 ms 是示例。保留现有[胜出判据](python/forest_p/_orchestration.py#L144)，在试探前判断是否值得付出成本。

工程边界也要可见。特定[分组上行优化](python/forest_p/hybrid.py#L764)要求动态调度、原生 libuv TCPStore、至少三个 rank、两到三台主机，且[原始梯度为 1–128 MiB](python/forest_p/_uplink_dispatch.py#L16)。[首批校准](python/forest_p/hybrid.py#L729)涉及四个 rank、SGD、FP32 等条件，[输入](python/forest_p/hybrid.py#L1739)还限定首批 8,192 行和长度 8。这些仅限制对应优化，普通路径可以继续运行。

### 第三，用一个现成模型检验泛化

建议首个外部任务选 [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) 短文本 LoRA。以下是根据[模型配置](https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/main/config.json)与本地实现做的静态分析，未运行该模型。

| 模型特征 | 当前专用路径 | 先做什么 |
| --- | --- | --- |
| 宽 896，中间层 4,864，SwiGLU | [FP32 前馈](python/forest_p/_mps_mlp.py#L34)是两层无偏置 GELU 与 4 倍中间宽度，[分块配置](python/forest_p/_mps_mlp_shader.py#L18)为 256、512。[编译 BF16 前馈](python/forest_p/_compiled_ffn.py#L64)还限定[固定形状](python/forest_p/_mps_ffn_geometry.py#L17)和[PyTorch 构建](python/forest_p/_mps_bf16_ffn.py#L17)。 | 先保留原生前馈测整步占比，确认瓶颈后再开发 SwiGLU 前反向。 |
| GQA，Q 为 14 头，K/V 各 2 头 | [打包注意力](python/forest_p/_torch_ops.py#L132)接收同头数 Q、K、V。 | 保留原注意力，逐项验证掩码、位置编码和反向。避免为了命中专用内核扩展 KV 占用。 |
| 词表 151,936，输入输出权重共享 | [M5 词嵌入](python/forest_p/_mps_token_embedding.py#L9)专用路径针对 65 × 512。[可选直接 AdamW](python/forest_p/_mps_adamw.py#L10)检查整组参数形状、顺序、超参和 PyTorch 提交。 | 先保留正确性门槛，验证共享权重和检查点往返，再按耗时扩大支持范围。 |

快路径不匹配仍可使用 PyTorch。建议提供按模型显式启停、可撤销的适配器，复用[已有的参数保留转换](python/forest_p/nn.py#L22)，减少用户照着[示例重写 forward](benchmarks/tiny_decoder.py#L98)的工作。当前[导入时注册全局优化器钩子](python/forest_p/__init__.py#L98)，已有静态派发开关和[训练报告](python/forest_p/_automatic_training.py#L796)。建议进一步展示按原生耗时加权的覆盖率、逐层回退原因、编译试探成本和峰值内存。

### 第四，冻结基座后，仅同步实际变化的状态

在冻结的 512 × 512 FP32 矩阵上加入两块秩 8 的可训练矩阵，连续两步都测到**上行梯度 32 KiB，下行权重 1,056 KiB，下行是上行的 33 倍**。这是普通内存路径发送前的正文大小，不含帧头和初始化。分组路径另有差分、压缩和复用机制，不能把这个比值当成网络加速倍数。

原因是[梯度仅打包可训练参数](python/forest_p/hybrid.py#L1900)，而[权重收集全部参数与缓冲区](python/forest_p/hybrid.py#L1391)。以 25,503,232 参数的八层用例估算，单个远端组、1 Gbit/s、原始 FP32 梯度上行后再全量权重下行，约 204 MB 的理想串行传输就需 1.63 秒。这是条件估算，不含压缩、计算重叠或协议开销。

可参照 [PEFT 适配器与基座分离格式](https://huggingface.co/docs/peft/en/developer_guides/checkpoint)。各端预装基座，入场校验指纹、布局和共享关系，日常仅同步适配器、其他实际更新参数和可变缓冲区。发生解冻、状态替换或版本变化时重新协商，必要时全量同步。固定适配器大小并扩大基座，验证稳态下行不再随冻结参数量线性增长。先与现有精确路径对齐，再考虑近似传输。

## 4　建议按三个里程碑验收

以下顺序和门槛是产品建议，未代表当前性能或开发工期。

| 顺序 | 交付 | 完成标准 |
| --- | --- | --- |
| P0　可信更新和基线 | 非有限梯度拦截、显式 token 归一化、统一计时口径、模型兼容性报告 | 异常步所有副本一致拒绝，无优化器状态前进。变长、空掩码和不同微批的更新与独立全批参考对齐。报告能解释每条路径是否实际执行。 |
| P1　先决定是否加机器 | 先建议、再自动选择设备组与根节点，给编译和试探设预算 | 在未参与调参的轻、重负载及网络变化上，与事后最快可行方案比较。建议初期以含启动、校准、验证和退出的总时间中位数落后不超过 5% 为目标，另报最坏退化。质量不过关一律不算胜出。 |
| P2　真实微调和故障续训 | 跑通一个现成模型的 LoRA，冻结基座只同步一次，提供 Python 混训断点重启 | 支持原生检查点与适配器往返。人为中断某个进程后，能从最近已提交步恢复模型、优化器、调度器、数据游标和随机状态。验证已提交样本无缺漏或重复，损失曲线对齐。 |

**统一基准建议。** 同一模型、相同初值、有效 token 顺序、全局批量、精度和优化器，分别测调优原生 PyTorch、forest-p 固定派发、在线派发、同机混合、双机不同根。Mac 加 MLX 等精度和默认配置两栏，NVIDIA 用[已有厂商适配](benchmarks/competitors.py#L97)核对实际命中，报告明确是部分层替换还是整套训练方案。可行时每档至少六对独立种子，交错执行顺序，区分冷启动和热缓存。主指标为到同一验证质量的总时间，未达标单独列出。同时报峰值内存、有效 token/s、同步等待和传输字节。若多机未超过最佳单机，优先比较将空闲机器用于独立实验的总完成时间。

注意 [hybrid_decoder_scaling.py](benchmarks/hybrid_decoder_scaling.py#L409) 的 native 模式仍构建 enabled=True 的模型，[计时](benchmarks/hybrid_decoder_scaling.py#L600)排除初始化与验证。它适合做相同算子下的扩展比较，纯 PyTorch 对照应另用 [train.py](benchmarks/train.py)。本地有大量验收材料，但 `.gitignore`（第 10 行） 默认排除 .training 和大部分 docs。建议公开一套精简的复现命令、构建指纹、逐种子结果及失败样例。当前目录也未见根许可证和 CI 工作流，若计划公开分发，先核实发布仓库是否已提供。

## 附录　可复现的 CPU 检查

本次选取 5 个测试模块，78 项中 75 项通过、3 项跳过。随后独立运行下列三个小实验。当前 hybrid.py SHA-256 为 32e4b14779c3f34fe642707d3e4346e0e4e4dfaf347e309cc68049cf1dfc95c9。测试数仅针对本次选取的模块。

```sh
PYTHONPATH=python:tests/python .training/runtime/bin/python -B -m unittest test_hybrid test_hybrid_microbatch test_orchestration test_cluster_membership test_training_report
```

在项目根目录使用已安装 PyTorch 的 Python，并设置 PYTHONPATH=python。脚本只使用内存 Store，记录的是普通发送函数收到的正文长度。内部接口变化后需同步调整观测点。

```python
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import torch
from forest_p.hybrid import HybridTrainer

torch.set_num_threads(1)
print("PyTorch", torch.__version__)

def probe(case):
    store = torch.distributed.HashStore()
    store.set_timeout(timedelta(seconds=15))

    def run(rank):
        m = torch.nn.Module()
        if case == "low_rank":
            m.base = torch.nn.Parameter(torch.eye(512), requires_grad=False)
            m.A = torch.nn.Parameter(torch.ones(8, 512) / 512)
            m.B = torch.nn.Parameter(torch.zeros(512, 8))
        else:
            m.p = torch.nn.Parameter(torch.zeros(()))
        opt = torch.optim.SGD(m.parameters(), lr=1.) if rank == 0 else None
        t = HybridTrainer(m, opt, store, rank=rank, world_size=2, device="cpu", prefix=case)
        sizes = []
        send = t._flat_put
        def measure(store, key, header, payload, **kw):
            sizes.append((key, len(payload)))
            return send(store, key, header, payload, **kw)
        t._flat_put = measure
        def loss(start, stop):
            assert (start, stop) == (rank, rank + 1)
            if case == "nonfinite":
                return m.p if rank == 0 else m.p.sqrt()
            if case == "token":
                targets = torch.ones(1) if rank == 0 else torch.full((9,), 2.)
                return (m.p - targets).square().mean()
            x = torch.full((512,), 1. + rank)
            return (m.base @ x + m.B @ (m.A @ x)).square().mean()
        try:
            record = t.step(2, loss)
            if case == "low_rank":
                t.step(2, loss)
                return sizes
            return record["loss"], m.p.item()
        finally:
            t.close()

    with ThreadPoolExecutor(2) as pool:
        print(case, list(pool.map(run, [0, 1])))

for name in ("nonfinite", "token", "low_rank"):
    probe(name)
```
