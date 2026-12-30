# 本机试跑何时可以提前结束

[运行示例](../README.md#试跑已经开始还能省时间吗) · [检查顺序与边界](../DEVICE_SELECTION.md#试跑中途检查) · [dev42 试跑前预检](CHALLENGE_BUDGET.md)

dev43 比较两件事。第一，重新检查已用时间，或再计算训练预测的下限，能否少做一些无用更新。第二，在验证质量相同的前提下，节省的时间能否让用户更早拿到结果。请先看各组的进程总耗时、选对设备次数和最差差距，再看试跑成本。

## 复核开发包

从 dev50 交付 ZIP 解压同版本源码，进入源码根目录。上一级的 `VALIDATION.json` 包含完整原始记录，输出文件须为新文件。以下命令仅依赖 Python 标准库，不启动训练。

```sh
python -B -S - <<'PY'
import json
from pathlib import Path
examples = json.loads(Path("../VALIDATION.json").read_bytes())["examples"]
for field, name in (("probe_cutoff", "cutoff.json"), ("cycle_resume_dev43", "resume.json")):
    with open(name, "x", encoding="utf-8") as out:
        json.dump(examples[field], out, allow_nan=False)
PY
python -B -S benchmarks/compare_probe_cutoff.py --check cutoff.json
python -B -S benchmarks/check_cycle_resume.py --check resume.json
```

`probe-cutoff-v1` 从窗口用时、启动时钟、候选成本与独立对照记录重新计算停止位置、完整候选评分、正式设备和统计结果。中途结束的记录不得进入完整预测、历史投票或首批推荐。离线复核可以发现记录间不一致，无法从耗时数字证明机器身份，或重建未运行的候选。

## 在本机重新测量

使用同版 `forest-p[hf]`，需要同一台 Mac 上有 CPU 和可用的 MPS，且二者是唯二合格设备。无需下载预训练权重。用空输出路径执行，下列第二条命令会实际启动 72 次训练，且包含多次独立导入。不要和其他压测同时运行。

```sh
python -B benchmarks/check_cycle_resume.py --output fresh-resume.json
python -B benchmarks/compare_probe_cutoff.py --output fresh-cutoff.json
python -B -S benchmarks/compare_probe_cutoff.py --check fresh-cutoff.json
```

## 如何比较

所有分支都从独立子进程运行 129 步，CPU 线程数为 4。每组同模型、同种子和输入。每个模型的三种分布分别用两个新种子，第二轮反向运行。统一准备的字节码用时单列，不计入每次训练。操作系统缓存、温度和后台活动可能改变结果。

| 模型 | 固定长度 | 交替长度 | 长序列占多数 | 目标时间 |
| --- | --- | --- | --- | --- |
| 原生 Transformer 复制任务，批量 7 | 6 | 4、12、4、12 | 12、12、12、4 | 2.274 秒 |
| 随机初始化的三层 GPT-2，批量 16 | 128 | 32、128、32、128 | 128、128、128、32 | 4.5 秒 |

GPT-2 在预跑中曾仅导入就超出 2.274 秒，因此在正式留出试验前将其目标固定为 4.5 秒。目标用于观察选择策略，不代表服务承诺。预跑不并入正式试验。每组验证损失最大差不得超过 `2e-4`。GPT-2 还核对初次损失、最终验证损失下降、全部有效目标数和可训练参数数。两种模型使用各自固定的验证集。这里只比较确定性小任务，不能推断真实语料的收敛质量。

| 分支 | 运行内容 |
| --- | --- |
| `cpu`、`mps` | 直接指定设备，取同组较快者作为端到端基线 |
| `off` | 试跑前核查时钟，允许启动后完整测完 |
| `elapsed` | 增加同步窗口边界的时间检查 |
| `bound` | 还计算评分公式可给出的最低训练预测 |
| `reuse` | 仅在交替输入上，用同一历史目录和零试跑预算启动。每个模型先用两个独立种子各做两台设备的手动训练，单列这四次费用 |

三种试跑分支都用独立空历史目录，回退为 MPS，只试 CPU，选择软预算均为 0.30 秒。目标从脚本入口开始，选择计时不包含脚本导入。固定长度计划试四次更新。交替输入计划抽第 0 至 5 步，长序列占多数时抽第 0、1、2、3、7、11 步。按 129 步计入尾部，前者两类批次数为 65 和 64，后者为 97 和 32。每种长度一次首步和两次后续测量。未完成的试跑不参加正式预测误差统计。

- `cases` 先记录 4 组共 8 次手动训练，再记录 12 组共 64 次留出对照。手动历史与留出任务的种子互不重叠。相同模型及长度分布的历史键必须相同，跨模型或分布必须隔离。
- `summary.copy` 和 `summary.gpt2` 各含 6 组。`_fixed`、`_alternating` 和 `_long` 各含 2 组。`median_gap_pct` 和 `worst_gap_pct` 对每组的进程总耗时计算相对较快合格固定设备的百分比差，负值表示本次更快。一次少量负值也可能来自运行波动。
- `wall_s` 从父进程启动子进程前到它退出，含启动、选择、训练、验证和退出。`startup_s` 汇总进入启动器前的耗时，`training_s` 仅含正式更新。`validation_s` 已包含在 `phases_s.callback_other`，不能再加一次。`selection_s` 包含调度、检查、试跑和清理。`trial_s` 仅统计试跑本身。`no_start`、`partial`、`completed` 三项区分试跑未开始、中途结束和完整测量。
- `cpu_worker_error_pct` 比较所有完整试跑的点估计与同组直接 CPU 的 `worker_end - worker_start`，包括拒绝 CPU 的情况。`cpu_training_error_pct` 单独比较训练循环。两者都是预测除以实际值再减一，按百分比表示。提前停止会改变有完整预测的样本范围，应优先看 `off` 的误差。
- `reuse.control_s` 记录建立手动历史的费用，`with_controls_s` 还包括两次留出任务。若用户已经拥有可比记录，可以单看 `reuse.total_s`。`uncertain_controls` 表示近期手动用时波动过大或优势不足，保留原回退。检查误选时应结合原始两次记录。

独立的 CPU 变长恢复测试比较从第 3 步续训至第 7 步与直接运行 7 步的逐步损失、有效计数、模型和优化器摘要。还会改变周期，检查拒绝恢复时原断点保持不变。
