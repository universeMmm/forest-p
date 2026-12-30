# 首次选择的顺序和时间目标

[运行单项任务](../README.md#按时间目标提前结束试跑) · [选择规则](../DEVICE_SELECTION.md#改变本机试跑顺序和停止条件) · [dev38 历史对照](LOCAL_TRIALS.md)

要回答三个问题。先试 CPU 能否减少选择用时，接受第一个满足目标的设备会不会误选，以及软预算可能超出多少。用同一份训练脚本比较两类任务。所有自动路径都从空缓存和空历史开始，避免把前一轮的结果当作首次选择。这个实验只比较各设备独立训练的情况。

## 复核已有的交付记录

在 dev39 或 dev40 解压出的源码目录执行，下列命令读取上一级目录的验证报告。仅需 Python 标准库。保留原文件，输出时请使用空闲文件名。

```sh
python -B -S - <<'PY'
import json
from pathlib import Path
examples = json.loads(Path("../VALIDATION.json").read_bytes())["examples"]
data = examples["trial_order"] if "trial_order" in examples else examples["current_comparison"]
with open("trial-order.json", "x", encoding="utf-8") as output:
    json.dump(data, output, allow_nan=False)
PY
python -B -S benchmarks/compare_trial_order.py --check trial-order.json
```

`--check` 重算配对、有效工作量、验证损失差距、候选顺序、试跑耗时、提前停止、预算判定、正式计时和分组统计。它还核对缓存内容、历史摘要以及不同顺序的键是否隔离。结果在 `summary.copy_192`、`summary.copy_512`、`summary.copy` 和 `summary.gpt2`。核对只能验证记录的内部一致性，不能独立证明硬件身份、机器负载和输入来源。dev38 的 `examples.comparison` 与 `examples.gpt2_local` 使用旧协议，独立保留。

## 从安装的 wheel 重测

需要同时提供 CPU 与 MPS 的 Mac 和安装了 `forest-p[hf]` 的环境。在同版源码目录运行。启动前请移除自定义的 `PYTHONPYCACHEPREFIX`，避免其他训练同时争用设备。脚本通过已安装的库运行，不需要下载模型或语料。

```sh
python -B benchmarks/compare_trial_order.py --output trial-order-new.json
python -B -S benchmarks/compare_trial_order.py --check trial-order-new.json
```

每条路径都单独启动 Python。脚本统一设置四个 CPU 线程，单独记录一次导入文件准备时间。每次从进程启动计时到退出，包含导入、模型与数据准备、选择、正式训练、验证、写入和退出。自动选择仅允许本机单设备，采用同进程试跑和正式训练。候选执行首步及三个后续更新。固定的 CPU 与 MPS 分别通过普通单机入口运行，全程不做自动选择。

| 路径 | 先试设备 | 试跑软预算 | 附加条件 |
| --- | --- | ---: | --- |
| `cpu`、`mps` | 不试跑 | 不适用 | 固定单设备对照 |
| `registered` | MPS | 30 秒 | 完整比较 |
| `cpu_first` | CPU | 30 秒 | 完整比较 |
| `target` | CPU | 30 秒 | 预计选择和正式执行合计不超过 2 秒时可提前接受 |
| `guard_mps`、`guard_cpu` | 分别为 MPS、CPU | 0.30 秒 | 依据已完成试跑预测能否再测一个 |
| `tight_cpu` | CPU | 0.10 秒 | 同样启用预算预测 |

1. **原生 Transformer 复制任务**使用种子 55911 至 55916，交错运行 192 和 512 步，每种长度三组。每组八条路径，共 48 次。每步 7 个样本，微批量 2，使用 FP32 和 SGD。同一长度的相邻组以相反顺序执行。
2. **Hugging Face GPT-2** 使用种子 55931 和 55932，每组五条路径，省去最后三条带预算预测的路径。两组顺序相反，共 10 次。模型随机初始化，三层，隐藏维度 256，四个注意力头，2,435,328 个可训练参数。词表和序列长度均为 128。输入为可回放的循环序列，关闭 dropout，FP32，带动量的 SGD，每步 16 个序列。按移位后有效 token 归一化，192 步共 390,144 个有效 token。该合成任务不能证明真实语料微调效果。
3. **质量约束**要求同组模型种子和输入一致，验证损失极差不超过 0.0002。GPT-2 首步损失极差也须符合此限制，最终验证损失须低于首步损失。检查通过后才统计耗时。
4. **估计和实耗**分开核对。试跑时用初始化、首步、其余步数乘以预热后计时中位数，另加波动余量和已用选择时间。若提前接受，`within_target` 比较选择与正式执行的实耗，进程外层时间不在目标内。只测完部分设备时不会生成完整校准。软预算只在候选之间检查，首个设备很快时可能低估第二个的成本。
5. **端到端差距**逐组使用 `100 × (路径总时间 / 较快固定设备总时间 − 1)`，报告中位数和最差值。`fastest_hits` 只表示选中同组更快的固定设备，仍需支付试跑成本。`overruns` 统计超过试跑预算的次数，`targets` 与 `within_target` 分别统计提前接受及实际达标的次数。不要把未提前接受的任务算入目标命中率。

dev39 交付包根目录的 README 列出该安装版的实际测量。dev40 保留这些历史数据，另附[按设备计算试跑预算的对照](LOCAL_BUDGET.md)。不同设备温度、系统调度和导入时间会影响每一组。三组或两组的小样本不足以推断默认策略，更不能推断 CUDA 与物理多机表现。
