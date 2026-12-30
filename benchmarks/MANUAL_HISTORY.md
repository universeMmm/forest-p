# 如何核对手动历史是否值得复用

[可运行示例](../README.md#用已有手动记录选择设备) · [区间和回退规则](../DEVICE_SELECTION.md#如何判断手动用时区间) · [dev43 试跑中途检查](PROBE_CUTOFF.md)

已有两轮手动记录，但其中一次明显更慢时，有三种可比较的做法。继续用原来的 `auto`，改用 `interval`，或选波动更大的设备再完整跑一次，然后用 `auto`。本实验把正式选择、专为复测花的时间和最初收集记录的成本分开报告。所有自动任务均禁用新试跑。

## 从交付包复核

从 dev50 交付 ZIP 中解压源码，进入源码根目录。下面的命令使用 Python 标准库，从上一级的 `VALIDATION.json` 取出原始结果，要求输出文件尚不存在。

```sh
python -B -S - <<'PY'
import json
from pathlib import Path
examples = json.loads(Path("../VALIDATION.json").read_bytes())["examples"]
for field, name in (("manual_history", "manual-history.json"), ("cycle_resume_dev44", "resume.json")):
    with open(name, "x", encoding="utf-8") as out:
        json.dump(examples[field], out, allow_nan=False)
PY
python -B -S benchmarks/compare_manual_history.py --check manual-history.json
python -B -S benchmarks/check_cycle_resume.py --check resume.json
```

`manual-history-v1` 按原顺序读取每次训练的摘要，重新计算设备区间、旧规则、所选补测设备、最近两次回退、实际选择和累计成本。重算时只使用该次决策之前已经得到的数据。校验不需要访问 SQLite、用户模型或网络，也不能证明原始测量来自哪台物理机器。源码包同时提供 dev43 的[原始结果复核入口](PROBE_CUTOFF.md)，历史实验与当前版本分开存放。

## 在本机重跑

在同一台 Mac 上使用同版 `forest-p[hf]`，需要 MPS 与 CPU 恰好是两台合格设备。示例使用合成数据和随机初始化权重，无需下载模型。请关闭额外压测，使用新的输出路径。第一条会运行 73 次独立进程训练。第二条在 CPU 上另行验证周期变长续训。

```sh
python -B benchmarks/compare_manual_history.py --output fresh-history.json
python -B benchmarks/check_cycle_resume.py --output fresh-resume.json
python -B -S benchmarks/compare_manual_history.py --check fresh-history.json
```

每次运行 129 步，CPU 4 线程，输入长度按周期变化。原生 Transformer 批量为 7，长度为 4、12、4、12。随机 GPT-2 为三层模型，批量为 16，长度为 32、128、32、128。GPT-2 每次有 162,288 个有效预测目标。验证输入长度固定。同一组内共享模型初值和输入。验证损失最大差不得超过 `2e-4`，GPT-2 还核对起始损失、验证损失下降和可训练参数数。单次额外复测和连续变慢的测试没有同种子设备对照，不计入同质量胜率。

| 阶段 | 次数 | 做法 |
| --- | ---: | --- |
| `control` | 16 | 两个模型各建自然和受控两套独立历史。每套两个新种子，每个种子各跑 CPU 和 MPS，第二组调换设备顺序 |
| `extra` | 4 | 各取一份历史副本，按两次手动正式用时的绝对差选出较不稳定的设备，用另一种子完整重跑一次。平手时优先 MPS |
| `holdout` | 50 | 自然计时每个模型 3 组，受控历史每个模型 2 组。每组各跑固定 CPU、固定 MPS、原 `auto`、`interval` 和补测后的 `auto`。前两组正反交错，第三组轮换顺序 |
| `drift` | 3 | 从原生复制任务的自然手动记录再复制一个隔离目录。连续两次增加等待，第三次去掉等待。只检查下一次设备偏好和理由 |

**人为延迟单列。** 在 `copy_delayed` 和 `gpt2_delayed` 的首组手动记录中分别让 MPS 和 CPU 作业额外等待 6 秒。`drift` 前两次回退各等 4 秒。等待发生在正式作业内、模型更新和验证之前。真实单调时钟继续计时，`metrics.test_delay_s` 记录实际等待。不会重写 SQLite 或训练耗时。其余训练没有注入等待，包含受控组的全部留出测量。实验用于触发边界，无法估计用户遇到慢启动的频率。

## 读懂报告

- `cases[].runs` 保存端到端耗时 `wall_s`、分段 `phases_s`、设备和判断依据 `metrics`，还有写入 SQLite 的数值摘要 `stored`。固定 CPU 和 MPS 不写历史，手动对照用 `--fixed-device`。各分支从相同手动记录的独立目录启动。成功的回退只提供负面反馈，不作手动样本，不形成投票或校准。
- `summary.copy`、`summary.gpt2` 是自然计时。对应的 `_delayed` 只含首轮手动记录带等待的场景，`summary.drift` 单列连续两次变慢后的状态变化。
- `arms` 中的 `auto`、`interval`、`repeat` 分别对应三种做法。`fastest_hits` 与每组较快的固定设备比较。`median_gap_pct`、`worst_gap_pct` 使用各任务相对固定最优设备的完整进程耗时差，正数表示更慢。选择规则读取的是工作进程内用时，用户等待还包括解释器启动、导入、调度和退出。统一准备的字节码成本在 `preparation.wall_s` 单列。
- `total_s` 只累计留出任务。`cost_with_repeat_s` 仅对 `repeat` 再加一次补测费用。`cost_from_scratch_s` 再加这套历史的四次手动费用。`savings_vs_auto_s` 从原规则的留出总时间扣除该方案的留出和补测时间。负值表示更慢。小样本时间差也可能来自负载或启动波动。
- 先检查 `local_fallback.reason`。选中较快设备有时来自默认顺序。若区间重叠、优势不达标或实际连续两次变慢，不能把默认设备碰巧选对算作新证据的贡献。判断是否值得专门测量时，还需计入所有采集费用。

本实验只比较同机的独立单设备选择。它不能验证物理多机、CUDA 和大规模语料训练。训练正确性与性能结论分开报告。
