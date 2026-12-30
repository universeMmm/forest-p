# 试跑只够一台或完全没有预算

[快速开始](../README.md#试跑预算只够一台或为零) · [策略和证据](../DEVICE_SELECTION.md#预算不足时用哪台设备) · [上一轮的预算对照](LOCAL_BUDGET.md)

本轮分别检验两个问题。第一次运行时，能否用同一条时间规则处理小模型与 GPT-2？没有新试跑预算时，以前独立执行的手动训练能否帮助选到更快的设备？以相同验证质量下从进程启动到退出的耗时为准。

## 复核交付包

在解压后的 dev42 源码目录复核 dev41 旧记录。使用原 dev41 开发包时可沿用其中的命令。开发包顶层的 `VALIDATION.json` 位于上一级目录。离线复算只用 Python 标准库，不启动训练。输出文件应为新文件。

```sh
python -B -S - <<'PY'
import json
from pathlib import Path
data = json.loads(Path("../VALIDATION.json").read_bytes())["examples"]["local_fallback"]
with open("local-fallback.json", "x", encoding="utf-8") as f:
    json.dump(data, f, allow_nan=False)
PY
python -B -S benchmarks/compare_local_fallback.py --check local-fallback.json
```

`examples.local_fallback` 的协议为 `local-fallback-v1`。`examples.local_budget` 保留 dev40 的 82 次对照。两者的种子和任务安排不同，不能直接相减来估计改进效果。

## 测量方法

使用一台具备 MPS 的 Mac，安装同版 `forest-p[hf]`，在源码目录执行下面的命令。请保证机器有足够内存和散热条件，避免同时启动其他训练。该脚本会真实运行 76 次训练。

```sh
python -B benchmarks/compare_local_fallback.py --output fresh-fallback.json
python -B -S benchmarks/compare_local_fallback.py --check fresh-fallback.json
```

- 统一准备导入字节码，准备开销单列为 `preparation.wall_s`。每次在新进程里使用 4 个 CPU 线程、FP32 和离线生成的数据。模型、训练和验证共用 [train_transformer.py](../examples/train_transformer.py)。每项计时包含解释器、导入、准备、选择、正式训练、验证、报告和退出。进程退出后对 SQLite 的核对不计时。
- 原生 Transformer 复制任务分别跑 192、512 步，每步 7 条样本。随机初始化的 GPT-2 跑 128、192 步，每步 16 条长度为 128 的序列，2032 个有效预测目标。使用 3 层、宽度 256 的小配置，无需下载预训练权重。所有任务使用相同的 512 步计时窗口。
- 每个模型的两种长度共用一份手动历史，测试长度隔离。先用 57100 至 57107 的种子，每种任务各用两组独立种子分别运行固定 CPU 和固定 MPS。交换先后顺序，共计 16 次。只取这批记录中匹配步数的正式执行时间，启动和退出仅计入获取记录的总成本。
- 再用 57200 至 57209 的种子做 10 组留出对照。每组交错执行下表 6 条路径，共 60 次。组内使用相同初值和数据。仅 `reuse` 能读取前面的手动记录。其余自动路径使用独立空目录，两个直接指定设备的对照不写历史。没有从本组最快设备反推首选设备或时间目标。
- 每组最终验证损失的最大差必须不大于 `0.0002`。GPT-2 还要满足相同的初始损失差上限且验证损失低于初始损失。若样本量、步数、有效目标数、历史身份、设备选择或质量不一致，脚本会停止。不会靠删除较慢的任务提高分数。

| 路径 | 对照的含义 |
| --- | --- |
| `cpu`、`mps` | 分别用 `--device` 直接执行。两者中端到端耗时较短的作为参照 |
| `zero` | 原规则，无历史、零试跑预算。当前设备列表下回退到 MPS |
| `hint` | 无历史、零试跑预算，所有任务都给出相同的 CPU 偏好。用于量化给错偏好的代价 |
| `challenge` | 无历史，用 `--local-fallback auto`，最多试另一台设备一次。0.30 秒软预算，目标为 1.5 秒加每步 0.006 秒，从脚本入口计时 |
| `reuse` | 零试跑预算，用 `--local-fallback auto` 和两组同长度手动记录。没有可信优胜者就保留原顺序 |

## 如何读结果

`summary.copy` 与 `summary.gpt2` 按模型汇总。`copy_192`、`copy_512`、`gpt2_128`、`gpt2_192` 分列长度。合计和分项使用同一批记录。先看 `fastest_hits`，再看 `median_gap_pct` 和 `worst_gap_pct`。每组差距按 `100 × (该路径用时 / 较快固定设备用时 − 1)` 计算。命中最快设备仍可能更慢，负差距也可能来自不同进程的波动。

`challenge` 的 `targets` 是提前接受次数，`within_target` 为这些作业从脚本入口到正式工作完成时达标的次数，`process_within_target` 则按整个进程的耗时核对。`overruns` 包含已经回退的超时试跑。`max_overrun_s` 表示超出试跑预算最多的秒数。不能把回退误计为达标。一次试跑不会产生完整校准。

`reuse.supported` 是手动记录足以判定回退设备的次数。`control_s` 是获取这些记录的全部进程时间。`including_controls_s` 将其与留出任务的 `total_s` 相加。若原本就要运行这些任务，可另看增量开销。对短任务，特意为选择设备补跑四次完整训练可能得不偿失。

[离线复核器](compare_local_fallback.py)从原始控制组记录重建中位数和波动门槛，从冷步和三个热步重建目标与决定，再核对正式执行、历史写入和汇总。它验证记录内部一致性，无法独立证明物理设备身份。小样本只说明当前主机和任务的表现，不能推断其他负载、变长任务、CUDA 或跨机收益。
