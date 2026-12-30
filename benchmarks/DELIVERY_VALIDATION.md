# forest-p 本机交付验收

本报告记录 0.4.0 本机验收。后续版本的校准费用、首批分配、首次达标和预训练双设备结果见[自适应调度验收](ADAPTIVE_VALIDATION.md)。

2026-12-15，Apple M5，16 GB 统一内存，macOS，CPython 3.13.14，PyTorch 2.15.0，Transformers 4.57.6，PEFT 0.18.1。所有新实测均在同一台 Mac 上完成。参考 [逐次记录、摘要和指标](delivery-m5.json)、[开发计划](../FOREST_P_ROADMAP.md) 与 [早期 P0 对照](P0_VALIDATION.md)。

**使用建议**　单次短任务优先单 M5，已有可靠计时再决定是否加入 CPU。真实 Qwen 的短文本微调、导出、重载和恢复已跑通。本次没有取得物理双机或 CUDA 的新结果。没有证据支持把异构联合设为所有任务的最快路径。

## 一、安装与正确性

| 环境 | 实际验证 |
| --- | --- |
| 基础包 | 无 PyTorch 环境导入训练、HF、调度和主机登记接口，运行实验规划示例 |
| torch | CPU 训练原生 Transformer。直接 5 步和第 2 步重启后继续到第 5 步，末步损失均为 1.8095243，验证损失均为 1.6503584。环境未装 NumPy，PyTorch 导入时有提示 |
| hf | 离线 BERT 小配置训练 2 步，10 个有效分类目标 |
| lora | 离线 Qwen2 小配置导出、重载。M5 运行预训练 Qwen2.5-0.5B，从精简检查点恢复 |

四个独立环境均通过依赖检查。示例运行时移除 `PYTHONPATH`，确认实际导入安装后的包。标准 wheel 的 87 个 Python 模块与源码逐文件比对，检查可选依赖和基础包零强制依赖。版本号沿用本地 0.4.0，尚未发布。示例、基准、数据与测试随源码分发。

源码完整回归共 730 项，697 项通过，33 项跳过，0 项失败。跳过项包括可选原生编解码 16 项、CUDA 15 项、Linux 共享内存 2 项。另构建了带 Rice 和精确梯度扩展的 Apple Silicon CPython 3.13 wheel，编解码专项 51 项全部通过。该扩展版完整回归 730 项，713 项通过，17 项跳过，0 项失败。不同构建的重复测试不累加。

- [TrainingJob](../tests/python/test_training_job.py) 对照原生 PyTorch 整批更新，覆盖微批、末尾余数、试跑后随机状态恢复和短任务的 OneCycleLR 上限。
- [Transformers](../tests/python/test_hf_adapter.py) 覆盖 BERT、GPT-2、Qwen2、Llama、DeepSeek-V2/V3 的 CPU 随机小配置、整批梯度对照、标签移位、padding、全掩码、PEFT 和验证。没有验证所有模型版本、MoE 辅助损失、QLoRA、Trainer 或大模型分片。
- [恢复](../tests/python/test_training_checkpoint.py) 覆盖跨进程随机流、带跳步的调度器、优化器、非持久化缓冲区、共享参数关系、损坏回退、写入中断、提交前非有限数值和重载后的类型转换溢出。检查点只从可信目录读入。未记录共享关系的早期试验快照如含权重绑定，会被拒绝。
- [辅助进程异常退出](../tests/python/test_shrink_resume.py) 使用一个 FileStore、两个逻辑主机和两个实际 CPU 子进程。在第 3 步前强制退出辅助进程，两个启动器均报告失败。默认拒绝改变名单，也拒绝换根主机。开启 `allow_shrink` 后从第 2 步继续。5 步共 40 个有效目标，存活者处理 32 个，退出者处理 8 个，模型、动量和学习率与连续参考逐项相等。再次恢复时无需重跑。此用例的梯度设计为精确可表示，不能保证任意跨拓扑任务逐位相等。

Rust 核心默认配置共 55 项通过。初次在工作区运行时，旧测试二进制仍引用临时发布目录，导致 5 个协议回放用例找不到输入。改成从 Cargo 测试包根目录读取后全部通过。Rust 集群在解压后的源码目录运行 45 项，含通常跳过的本机回环、上传中断、工作进程重启和检查点迁移，全部通过。未计入 Python 统计。

## 二、设备选择与端到端耗时

[首轮留出对照](validate_selection.py) 使用固定版本的选择器。TinyDecoder 四层，宽度 256，4 头，前馈宽度 1024，共 3,214,080 个参数。FP32 AdamW，全局批量 64，MPS 和 CPU 微批上限分别为 16 和 8，CPU 4 线程。固定长度 128，变长依次循环 16、96、32、128、64。各组从同一份输入和初值开始，串行启动独立进程，组间交替调整路径顺序。计时从启动解释器前到退出，含试跑、训练、验证和报告，不含统一制备输入。单位为秒。

| 种子 | 步数 | 原生 PyTorch M5 | 手动 M5 | 手动 M5＋CPU | 首次自动 | 强制校准 | 复用校准 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 51201 | 128 | 14.839 | 10.796 | 11.480 | 10.820 | 16.649 | 10.775 |
| 51202 | 256 | 30.009 | 20.433 | 20.353 | 20.017 | 26.450 | 20.320 |
| 51203 | 320 | 36.846 | 28.052 | 30.966 | 26.116 | 32.469 | 28.079 |
| 51204 | 512 | 57.705 | 40.718 | 42.893 | 48.907 | 48.127 | 41.766 |
| 51205 | 128 变长 | 10.447 | 7.455 | 9.294 | 7.330 | 13.074 | 7.372 |

30 次训练同组验证损失最大差约 4.77×10⁻⁷，预设容差为 2×10⁻⁴。每个自动组最终都选了 M5。首次自动仅在 512 步校准，耗时约 6.85 秒。强制校准对照为每组新建缓存，复用对照读取该缓存的原始计时。复用耗时单列，实际用户须计入获取缓存的代价。

每组按 `本次耗时 / 三个合格固定对照中的最短耗时 − 1` 计算。首次自动中位数 −1.65%，最差 +20.11%。强制校准中位数 +29.96%，最差 +75.38%。复用校准中位数 −0.16%，最差 +2.57%。同设备的负差主要反映计时波动。每个任务只有一个种子，不能据此估计高分位延迟或普遍收益。此处比较固定训练步数后的同质量结果，尚未比较达到指定质量的首次时间。

**512 步后续复核**　用新种子 51501，预先指定试跑成本 6 秒，每次可能节约 2 秒，任务只跑一次。带估计的自动路径跳过试跑，单 M5 用 39.146 秒。手动双设备 38.094 秒，手动 M5 39.024 秒。不给估计时自动选中了双设备，含 5.981 秒试跑共 45.245 秒。相对最快固定方案分别慢 2.76% 和 18.77%。这次验证了成本判断起作用，默认没有先验时仍可能多花时间。已与首轮留出结果分开存放，未并入中位数。

**本地历史**　[10 次训练](validate_history.py) 使用 12 步任务。种子 51401 至 51403 各收集一次手动 M5 与双设备对照。51404 首先读取已有历史，选中 M5，耗时 2.490 秒。更换链路标识后没有复用旧历史，耗时 2.370 秒。随后手动 M5 和双设备分别用 2.360 和 3.554 秒。各组验证损失相同。只验证了记录与失效行为，首批分片仍用于诊断，未验证物理链路变化的识别率。历史中的内部计时只覆盖正式运行区间，不能替代外部进程计时。

## 三、真实 Qwen 微调与同步

使用 [Qwen2.5-0.5B 官方权重](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987)，文件 SHA-256 见逐次记录。FP32、Q/V 秩 8、alpha 16，共 540,672 个可训练参数，种子 737，AdamW 学习率 0.0001，批量 2，微批 1，序列上限 32。训练和验证各使用仓库的 8 和 4 条短文本。

1. 单 M5 训练 4 步，109 个有效训练目标，52 个验证目标，验证损失由 3.746882 降至 3.687579。冻结基座摘要未变，适配器已更新。重新加载基座和 PEFT 适配器后，首条验证样本的最大 logit 差为 0，整组验证损失相同。小样本只用于验证训练流程。
2. 独立进程先训练 2 步，再重启至 4 步。省略冻结权重的检查点分别为 6,826,745 和 6,827,001 字节。恢复与连续训练逐步损失、训练参数摘要和验证损失完全相同。恢复仍需要相同基座和分词数据。
3. [同步对照](compare_frozen_sync.py) 另跑 2 步。单 M5 训练与同步 0.435 秒、含初始化与验证 3.564 秒。M5＋CPU 分别为 0.454 和 4.527 秒。验证损失相差 1.54×10⁻⁶，最大适配器参数差约 1.44×10⁻⁴。两线程用 HashStore 模拟两组，CPU 端逐步观察到上行 2,165,514 字节，下行 2,162,924 和 2,162,925 字节，包含帧开销。此计时不含解释器启动，也没有经过物理网络。未对真实模型做全量权重传输。

[小模型对照](compare_frozen_sync.py) 的 CPU 两线程采用相同初值，三步的验证损失差为 0。每步完整下行约 1,605,750 字节，精简后约 32,878 字节。另用 [编码对照](compare_adapter_encodings.py) 为小模型增加三层冻结投影，将完整状态扩大到 4,751,364 字节。取相邻两步，单线程三次中位数如下。

| 路径 | 数据载荷字节 | 准备与接收合计约毫秒 |
| --- | ---: | ---: |
| 完整原始状态 | 4,751,364 | 0.004 |
| XOR 差分 | 31,809 | 12.58 |
| 4 KiB 变化块 | 23,678 | 3.74 |
| 仅必要状态，原始格式 | 32,772 | 0.001 |

合成速率提示只用于触发现有编码策略，实际编解码和回放均逐字节一致。表中不含打包、帧头、首次同步、梯度与网络，完整和精简打包另需约 0.271 和 0.008 毫秒。精简状态低于差分编码的 4 MiB 门槛，完整状态也未达原生大块编码的尺寸要求。变化块的载荷最小。精简路径的打包与编解码成本较低。真实网络条件下的净收益仍需测量。

## 四、两项独立实验的完工时间

[实验比较](compare_experiments.py) 中，每组有两项各 32 步的训练。使用串行运行的单任务实耗建立离线估计，独立并行通过两个进程实跑。计入进程启动、收尾和并发争用。各任务相对自身 M5 参考的最大验证损失差 2.38×10⁻⁷。单位为秒。

| 种子 | M5 串行 | 双设备逐项联合 | CPU 串行 | M5 与 CPU 各跑一项 | 交换并行分工 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 51301、51302 | 7.621 | 9.939 | 15.075 | 7.993 | 未测 |
| 51303、51304 | 7.494 | 9.951 | 15.379 | 7.832 | 8.906 |

第一组估计并行只需 7.504 秒，旧规则选错。后续引入可调的 5% 最小收益门槛，回放第一组会保留单设备。第二组在新种子上正确选择 M5，原始耗时估计也支持该结论，无法单独证明门槛的普遍作用。当前给出计划供使用者选择，未提供无人值守作业队列。

## 五、复现

以下命令从源码根目录运行。用独立环境，输出目录每次换新。TinyDecoder 需要示例语料，Qwen 需要用户另行准备上文指定的本地目录。使用 CUDA 时需要更换相应设备参数并创建新结果目录。Qwen 同步脚本当前仅覆盖 CPU 或 MPS。

```sh
python -m pip install ".[lora]"
python -B -m unittest discover -s tests/python
python benchmarks/train.py prepare --data .training/tiny-shakespeare.txt
python benchmarks/validate_selection.py --accelerator mps --output .training/holdout
python benchmarks/validate_selection.py --accelerator mps --with-prior --output .training/with-prior
python benchmarks/validate_history.py --output .training/history
python benchmarks/compare_experiments.py --accelerator mps --steps 32 --seeds 51303 51304 --output .training/jobs
python benchmarks/compare_frozen_sync.py --device cpu --steps 3 --batch-size 5 --cpu-threads 1 --output .training/light.json
python benchmarks/compare_adapter_encodings.py --output .training/encodings.json
```

```sh
MODEL=/path/to/Qwen2.5-0.5B
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
python benchmarks/compare_frozen_sync.py --device mps --model-dir "$MODEL" --steps 2 --cpu-threads 4 --output .training/qwen-sync.json
python examples/finetune_qwen.py --device mps --model-dir "$MODEL" --train examples/data/forest-train.txt --validation examples/data/forest-valid.txt --steps 4 --output .training/full
python examples/finetune_qwen.py --device mps --model-dir "$MODEL" --train examples/data/forest-train.txt --validation examples/data/forest-valid.txt --steps 2 --checkpoint-dir .training/progress --checkpoint-interval 2 --output .training/first
python examples/finetune_qwen.py --device mps --model-dir "$MODEL" --train examples/data/forest-train.txt --validation examples/data/forest-valid.txt --steps 4 --checkpoint-dir .training/progress --checkpoint-interval 2 --resume --output .training/resumed
```

打包和校验可用 `python -m pip wheel . --no-deps -w dist`，然后运行 `python -B -S benchmarks/check_wheel.py dist/forest_p-0.4.0-py3-none-any.whl`。可选扩展在构建环境设置 `FOREST_P_BUILD_RICE=1` 与 `FOREST_P_BUILD_EXACT_GRADIENT=1`，并确保有编译器和可用的 Zstd。两种构建分开验收。历史文件保留原种子、误选和代码摘要，后续修订可能改变来源摘要和时序，复测时应重新生成整组对照。
