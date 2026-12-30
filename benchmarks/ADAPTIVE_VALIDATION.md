# 设备选择、达标时间和预训练微调对照

2026-12-15 · [逐次结果](adaptive-m5.json) · [上一轮验收](DELIVERY_VALIDATION.md) · [开发计划](../FOREST_P_ROADMAP.md)

在同一台 16 GB Apple M5 Mac 上完成 68 次 TinyDecoder 训练和 6 次预训练 Qwen LoRA 训练。macOS、CPython 3.13.14、PyTorch 2.15.0、Transformers 4.57.6、PEFT 0.18.1。所有性能测试串行运行，独立进程间交替变换顺序。各小节使用独立输出目录。两个模型计时起止点不同，耗时只在组内比较。

**实用结论**　这台机器上，达到短任务目标时优先考虑单设备。512 步固定任务中，已有校准历史能帮助跳过昂贵的试跑，手动 M5＋CPU 仍然最快。首批重分配收益依赖于微批形状，保持默认关闭。所有数字都来自一台 Mac，尚未验证当前版本在 CUDA 或真实双机上的表现。

## 首次达到验证损失目标

[达标基准](validate_quality.py) 使用四层 TinyDecoder、FP32 AdamW、批量 64，MPS 与 CPU 微批上限分别为 16 与 8，CPU 使用 4 个线程。每组共享初值、数据和验证集。51801、51802 固定长度 128，51803 按 16、96、32、128、64 循环。每 16 步在 CPU 上验证一次，最多 96 步，损失不高于 2.75 即同步停止。步数上限未落在检查点时也验证。只知道首次观测达标的时刻。

表内单位为秒。TinyDecoder 各节总耗时从启动解释器前计到进程退出，包含选择、加载、训练、验证、写报告，排除统一制备输入。原生列为 M5 上的 PyTorch 原生算子，其余列使用 forest-p。首次自动不带历史，强制校准单独建缓存，复用读取该缓存。

| 种子 | 原生 | 单 M5 | CPU | M5＋CPU | 首次自动 | 强制校准 | 复用 | 首次达标步数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 51801 | 6.462 | 4.963 | 10.525 | 6.080 | 5.011 | 10.978 | 4.924 | 48 |
| 51802 | 6.387 | 4.887 | 10.671 | 6.093 | 5.021 | 11.047 | 4.995 | 48 |
| 51803 | 4.306 | 3.654 | 6.610 | 4.976 | 3.700 | 8.974 | 3.676 | 48 |

21 次均达标，共同检查点相对原生的最大损失差为 4.77×10⁻⁷，容差 2×10⁻⁴。两组定长各处理 393,216 个 token，变长处理 202,752 个。未达标或曲线超差时保留记录并排除该项的速度比较。按每组耗时除以前四个合格对照中的最短耗时再减一计算差距。首次自动中位数 +1.27%，最差 +2.73%。复用中位数 +0.62%，最差 +2.22%。强制校准中位数 +126.04%，最差 +145.62%。每组最快固定方案均为单 M5。三组不足以推算高分位延迟。

## 跨步数的校准费用

[校准费用对照](validate_cost_history.py) 关闭计时缓存，只为历史路径开启本地统计。两次 128 步作业以种子 51601、51602 收集完整校准，总耗时 16.841、16.805 秒，其中校准约 6.071、6.056 秒。对后续 512 步作业，根据同一候选相对单设备的配对耗时差和波动，估算试跑至少约需 6.056 秒，乐观收益约 3.981 秒。这些是调度估计，不能保证上下界。

| 种子 | 手动 M5 | 手动 M5＋CPU | 无历史自动 | 有历史自动 | 有历史相对最快手动 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 51603 | 38.965 | 36.877 | 43.780 | 38.991 | +5.73% |
| 51604 | 38.917 | 37.535 | 44.452 | 39.131 | +4.25% |

两次新校准都选双设备，两次历史判断都跳过试跑并选择单 M5。验证损失最大差约 2.38×10⁻⁷。对最快手动方案的耗时差中位数从 +18.57% 降到 +4.99%。最差仍为 +5.73%。两次跳过试跑共节省 10.11 秒，低于两次前置校准合计的 12.13 秒。已有有效缓存时优先复用，避免为收集历史主动重复校准。

## 首批分配消融

[配对脚本](validate_first_batch.py) 固定 M5 和 CPU，每组 12 步。各阶段用前三个种子独立采集，再按后续种子交错测试普通分配和显式开启历史首批建议。差距为后者耗时除以前者再减一。中位数和最差值包含未采用建议的任务。

| 阶段与种子范围 | 批量 | 采用建议 / 配对 | 首步中位数 | 训练中位数 | 整次中位数 | 整次最差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 加保护前 51701–51709 | 64 | 4 / 6 | +13.29% | +3.33% | +1.18% | +6.16% |
| 加保护后 51901–51907 | 64 | 0 / 4 | −3.51% | −0.92% | +2.05% | +3.64% |
| 加保护后 51921–51927 | 128 | 3 / 4 | −9.30% | −0.94% | −1.21% | +0.29% |

保护前，原分配 48 / 16 改为 40 / 24 或 41 / 23。MPS 出现新的不满微批，4 次实际调整的首步全部变慢。保护后拒绝新增 MPS 尾批形状，同方向两次无改善后也会暂停建议。批量 64 全部保留对照分配，差距含运行波动和判断开销。批量 128 的 3 次实际调整从 85 / 43 改为 80 / 48，另一次 78 / 50 被拒绝。损失最大差约 2.38×10⁻⁷。保护前的记录是开发阶段快照，当前版本复跑不会重现被拦截的分配。每次快照的关键模块摘要见 JSON。不同阶段使用不同种子，不能据此量化保护条件本身的因果收益。

## 预训练 Qwen 微调

[Qwen 集群训练](qwen_cluster.py) 读取[与首轮相同的本地权重](DELIVERY_VALIDATION.md#三真实-qwen-微调与同步)，Qwen2.5-0.5B，FP32、Q/V 秩 8、alpha 16，540,672 个可训练参数。AdamW 学习率 0.0001，2 步，全局批量 2，微批 1，长度上限 32，4 个 CPU 线程。训练 53 个有效 token，验证 52 个。联合模式用同机两个逻辑节点和 FileStore。两个种子互换设备运行顺序。每个数字为一次观测。

| 种子 | 单 M5 秒 | CPU 秒 | 同机联合秒 | 联合相对最快单设备 | 三者最大验证损失差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 737 | 7.662 | 5.955 | 8.520 | +43.06% | 5.82×10⁻⁵ |
| 738 | 6.234 | 6.300 | 8.284 | +32.88% | 6.90×10⁻⁵ |

Qwen 计时从协调节点进入启动函数到所有本地工作进程退出，包括导入 PyTorch、加载、初值摘要、建模、等待、训练、验证和最终核验，排除解释器启动和最后一次发布文件。对应三种方式的训练段分别为 0.368、0.521、0.562 秒和 0.351、0.526、0.532 秒。短作业启动与校验占主导，未测长程收敛。

[比较工具](compare_qwen_cluster.py) 在两组中均核对了同一基座、初始适配器、分词结果、训练设置、有效计数和逐步损失。训练前后冻结摘要相同，每次联合运行的两个最终适配器摘要相同，三种路径间逐步损失最大差 6.58×10⁻⁵。两个种子各两步合计，辅助进程上行梯度分别为 4,331,066 和 4,331,067 字节，下行权重为 4,325,880 和 4,325,881 字节。仅含 Store 中可见的训练帧及帧元数据，排除初始化、其他控制流和网络头部。公布的报告中已把同一主机的名称摘要替换为同一匿名值。

### 本机复现

从干净源码目录运行，每次使用新输出目录。TinyDecoder 先准备示例语料。已准备输入时可跳过下载步骤。Qwen 另需准备本地权重与分词器。

```sh
python -m pip install ".[lora]"
python benchmarks/train.py prepare --data .training/tiny-shakespeare.txt
python benchmarks/validate_quality.py --accelerator mps --output .training/quality
python benchmarks/validate_cost_history.py --accelerator mps --output .training/cost
python benchmarks/validate_first_batch.py --seed 51901 --pairs 4 --output .training/first64
python benchmarks/validate_first_batch.py --seed 51921 --pairs 4 --batch 128 --output .training/first128
```

```sh
MODEL=/path/to/Qwen2.5-0.5B
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
python benchmarks/qwen_cluster.py --model-dir "$MODEL" --mode single --devices mps --cpu-threads 4 --steps 2 --seed 737 --output .training/mps.json
python benchmarks/qwen_cluster.py --model-dir "$MODEL" --mode single --devices cpu --cpu-threads 4 --steps 2 --seed 737 --output .training/cpu.json
python benchmarks/qwen_cluster.py --model-dir "$MODEL" --mode local-pair --devices mps cpu --cpu-threads 4 --steps 2 --seed 737 --output .training/pair.json
python benchmarks/compare_qwen_cluster.py --single-a .training/mps.json --single-b .training/cpu.json --pair .training/pair.json --output .training/compare.json
```

第二组将种子改为 738，逆序跑联合、CPU、M5，再按相同的设备顺序比较。每组更换所有输出文件。

### Mac 与 CUDA 物理双机复现

下方的 Mac 与 CUDA 组合仍待实测。使用两台 Mac 时请看 [M5 与 M4 的六组实测及 SSH 隧道复现](QWEN_MACS.md)。

仅限已授权的可信内网。两台主机准备相同版本的源码、权重、输入文件和依赖。每台设备需能容纳完整模型，两个操作系统主机名须不同。主机名检查只避免明显误用，不能证明物理隔离。先在 Mac 与 CUDA 主机分别运行上述单设备命令，第二台使用 `--devices cuda:0`。两侧设置本机的 `MODEL` 路径、同一个可达的协调机地址 `MASTER`、端口 `PORT` 和本次全新标识 `RUN`。以下两行需要在对应主机分别启动。先启动 Mac，确保另一侧在超时前加入。

```sh
# Mac
python benchmarks/qwen_cluster.py --model-dir "$MODEL" --mode physical --devices mps cuda:0 --node-rank 0 --master-addr "$MASTER" --master-port "$PORT" --prefix "$RUN" --cpu-threads 4 --steps 2 --seed 737 --output .training/physical.json
# CUDA 主机
python benchmarks/qwen_cluster.py --model-dir "$MODEL" --mode physical --devices mps cuda:0 --node-rank 1 --master-addr "$MASTER" --master-port "$PORT" --prefix "$RUN" --cpu-threads 4 --steps 2 --seed 737
```

将三份报告放在一起，使用上述比较工具，依次给出 M5、CUDA、物理联合报告。两步用于检查流程。性能验收仍需更长任务、至少六对交错试验、失败记录和真实网络开销。
