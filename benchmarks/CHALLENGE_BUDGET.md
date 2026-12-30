# 试跑前检查剩余时间与周期变长输入

[训练示例](../README.md#按周期改变输入长度) · [目标和试跑预算](../DEVICE_SELECTION.md#试跑前还剩多少时间) · [dev41 历史对照](LOCAL_FALLBACK.md)

两台可用设备中只试一台时，首次试跑可能发生在目标时间用完之后。dev42 分别检查已用时间、候选预留和输入变化。未达目标时仍按原计划正式训练。预检本身无法证明哪一台更快。

## 离线复核

进入解压后的 dev50 源码目录，开发包的 `VALIDATION.json` 位于上一级目录。下面的命令只使用 Python 标准库，不需要 PyTorch，输出文件须为新文件。

```sh
python -B -S - <<'PY'
import json
from pathlib import Path
examples = json.loads(Path("../VALIDATION.json").read_bytes())["examples"]
for field, name in (("challenge_budget", "timing.json"), ("cycle_resume_dev42", "restart.json")):
    with open(name, "x", encoding="utf-8") as out:
        json.dump(examples[field], out, allow_nan=False)
PY
python -B -S benchmarks/compare_challenge_budget.py --check timing.json
python -B -S benchmarks/check_cycle_resume.py --check restart.json
```

`examples.challenge_budget` 使用 `challenge-budget-v1` 协议。`examples.cycle_resume_dev42` 单独记录变长断点续训。`examples.local_fallback` 保留 dev41 的 76 次对照。历史数据不计入新训练，不能用跨版本时间差替代同组比较。

## 重跑与数据范围

如需原版本行为，使用 dev42 的源码和 `forest-p[hf]`。在新版运行会得到新版的计时。请在对应环境的源码目录执行。恢复验收仅用 CPU。计时实验需要同一台 Mac 上可用的 CPU 和 MPS，会真实运行 80 次训练。

```sh
python -B benchmarks/check_cycle_resume.py --output fresh-restart.json
python -B benchmarks/compare_challenge_budget.py --output fresh-timing.json
```

- 两个模型各使用 5 组新种子，合计 58320 至 58329。固定长度组执行 128、192 步，变长组执行 128、192、129 步。最后一组检查周期不整除时剩余的短批。模型、验证集与初始化在同一组内相同。交换 CPU 和 MPS 以及两种策略的先后顺序，并轮换各对照在组内的位置。
- 每项使用独立进程和 4 个 CPU 线程，按 FP32 和 SGD 执行。统一准备导入字节码的时间为 `preparation.wall_s`，不计入各次训练。每次计时包含解释器、导入、准备、选择、正式执行、验证、报告和退出。SQLite 回执在进程退出后核对。
- 复制任务每批 7 条样本，固定长度 6 或重复 4、4、4、12。随机初始化的 GPT-2 每批 16 条，固定长度 128 或重复 32、32、32、128。保留原验证集，不用训练中的最后一种长度替代。GPT-2 的有效目标总数按每步 `16 × (长度 − 1)` 累加。
- 目标从脚本入口计时，含框架导入、选择和正式执行。`reserved` 单独从选择开始计时。试跑上限为 0.30 秒，正在进行的更新不会中止。固定长度试跑最多 4 步。变长试跑最多 6 步，取全局第 0、1、2、3、7、11 步。每种长度分别估算首次开销、热步中位数与绝对中位差，按真实出现次数加权。
- 所有自动路径从空记录开始。每组 8 次训练的最终验证损失差上限为 0.0002。GPT-2 的初始损失差也受同一容差限制，且所有验证损失都要低于初始损失。核对真实训练步数、有效目标数和计时区间。任一条件未满足，脚本停止。

| 路径 | 试验条件 |
| --- | --- |
| `cpu`、`mps` | 在命令行直接指定设备。本组全程较短者作为合格参照 |
| `zero` | 零试跑预算，无可复用记录，本机按原顺序选 MPS |
| `plain`、`guard` | 按同一时间目标，只试回退设备之外的一台。目标为 1.5 秒加每步 0.006 秒，后者开启启动前检查 |
| `expired_plain`、`expired_guard` | 把时间目标故意设为 0.001 秒，观察两种方法是否还会启动试跑。仅用于验证过期处理 |
| `reserved` | 选择开始后目标为 0.20 秒，给 CPU 试跑预留 0.25 秒，检查预留是否能在试跑前阻止启动。这是人为构造的边界 |

## 如何读报告

`summary.copy` 和 `summary.gpt2` 各含五组。后缀 `_fixed` 和 `_cycle` 分别列出固定和变长子集。`median_gap_pct` 和 `worst_gap_pct` 是各组 `100 × (本路径全程时间 / 同组较快的固定设备全程时间 − 1)` 的中位数和最大值。正值表示更慢。`fastest_hits` 只核对设备，不证明整次更快。

`target_skips` 和 `reserve_skips` 统计两种目标预检跳过的次数。`completed` 是实际完成的试跑数。`trial_s` 是试跑本身的总秒数，`selection_s` 还包含整个选择流程。`overruns` 统计选择超过试跑上限的次数。没有试跑时不算超时试跑。`targets` 只统计实际提前接受的次数，`within_target` 统计其中按目标时钟达标的次数。整次作业的时间可能更长。

请把普通目标的结果和人为过期、预留不足的结果分开。小样本的启动、负载和训练耗时有波动。跳过一次试跑能省掉相应计算，仍有可能遇上更慢的训练。这里没有验证任意长度分布、CUDA 或跨机网络。

## 恢复验收

[断点脚本](check_cycle_resume.py)对两个模型分别跑 3 步、恢复到 7 步，再从同一初值连续跑到第 7 步。复制任务的长度周期为 4、8、6、12，GPT-2 为 8、16、12、24。改变尚未执行的第 4 项应被拒绝，且已有文件摘要不能变化。恢复原配置后，断点中的 CPU 优先于试跑策略。脚本核对零试跑、逐步损失、有效目标数、验证结果、模型和优化器状态摘要。回执不含原始张量，离线检查只能核对记录的一致性。
