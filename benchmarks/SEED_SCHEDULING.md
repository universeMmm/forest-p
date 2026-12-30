# 多种子调度的使用与验收

[回到首页](../README.md#选择串行并发或联合训练) · [调度接口](../EXPERIMENT_GUIDE.md#比较多台设备上的串行方案) · [完整示例](../examples/schedule_seeds.py) · [实测脚本](compare_seed_scheduling.py)

## 从真实任务开始

从 dev50 交付包解压源码并进入源码目录，wheel 和 `VALIDATION.json` 在上一级。安装 `torch` 依赖可以运行 `forecast`。运行 `masked_gpt` 及完整对照需安装 `hf`，使用随机初始化的微型 GPT‑2，无需下载权重。

```sh
python -m pip install "../forest_p-0.5.0.dev50-py3-none-any.whl[hf]"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
python examples/schedule_seeds.py forecast --seeds 17 18 --history-dir ./cpu-history --mode series-cpu
python examples/schedule_seeds.py forecast --seeds 19 20 --history-dir ./cpu-history --mode inspect
```

第一条训练命令在同一个进程里依次训练两个种子。第二条只查看记录。查看 `plan.history.series` 中的 `samples`、`needed` 和 `rejection`。至少需要两次质量合格且计时稳定的整组训练。若顶层 `confirmation` 有值，并且希望下一批实际任务按它给出的设备执行，可以运行下面的命令。

```sh
python examples/schedule_seeds.py forecast --seeds 19 20 --history-dir ./cpu-history --mode confirm
python examples/schedule_seeds.py forecast --seeds 21 22 --history-dir ./cpu-history --mode inspect
```

只有 `plan.selected` 非空时，`--mode auto` 才会训练。它会重新规划，记录不足时 `report` 为空。确认成功只表示该批完成。计时超出允许的区间时仍可能只保留一条记录。没有可确认的方案时 `confirm` 会拒绝执行。`inspect` 和 `confirm` 各自读取最新历史，如需绑定同一份计划，使用 Python 接口。

## 可选分工

Mac 上显式加入 MPS，如下所示。配置、软件、线程数或加载方式变化后请更换 `--environment`。每次命令都用相同设备集合和环境标识。每组中的两个种子必须互异，低 32 位也不能相同。不同组仅在任务量可比时共享历史。

```sh
python examples/schedule_seeds.py masked_gpt --accelerator mps --seeds 31 32 --history-dir ./both --mode series-cpu
python examples/schedule_seeds.py masked_gpt --accelerator mps --seeds 33 34 --history-dir ./both --mode series-accelerator
python examples/schedule_seeds.py masked_gpt --accelerator mps --seeds 35 36 --history-dir ./both --mode inspect
```

| 模式 | 一次命令的任务 | 对后续选择的影响 |
| --- | --- | --- |
| `series-cpu`、`series-accelerator` | 单个解释器按顺序执行两个种子，重新建模和创建优化器 | 记录一条整组计时，分别对应 CPU 或加速器 |
| `parallel` | 加速器做第一项，独立 CPU 进程做第二项 | 只有真正重叠的回调可提供并发证据，不据此推算单项独跑时间 |
| `joint` | 每个种子各自启动一组联合训练进程，顺序执行 | 分别为两个任务记录联合训练时间 |
| `joint-shared` | 两个种子共享一组联合工作进程 | 仅作手动对照，不写入调度历史 |
| `inspect`、`auto`、`confirm` | 只预览、执行当前计划、显式确认待定串行方案 | 预览不训练，另外两种最多执行一种分工 |

`--max-concurrent 1` 限制同时执行的独立任务数，单个任务仍可使用多个设备。`--accelerator cuda:0` 要求只暴露一块 CUDA 设备，当前交付没有这条路径的实机数据。示例限定本机，联合训练使用 FileStore。独立进程避免两个训练任务争用全局随机状态。请用本来的任务积累历史，完整基准会重复训练同一组输入，另付历史采集费。

## 如何复核交付数据

本节提取 dev47 的历史实测。以下命令使用标准库，不启动训练。目标文件必须尚不存在。请保留解压出的脚本原文。

```sh
python -B -S - <<'PY'
import json
from pathlib import Path
records = json.loads(Path("../VALIDATION.json").read_bytes())["examples"]
for key, name in (("seed_scheduling", "schedules.json"), ("cycle_resume_dev47", "cycle.json")):
    with Path(name).open("x", encoding="utf-8") as f:
        json.dump(records[key], f, allow_nan=False)
PY
python -B -S benchmarks/compare_seed_scheduling.py --check schedules.json
python -B -S benchmarks/check_cycle_resume.py --check cycle.json
```

要在支持 MPS 的 Mac 上重新测量，先装好同版 wheel 及 `hf` 依赖，再使用新的输出路径。

```sh
python -B benchmarks/compare_seed_scheduling.py --output new-schedules.json
python -B -S benchmarks/compare_seed_scheduling.py --check new-schedules.json
```

## 如何读结果

两种任务各用 6 组种子。每次流程在源码树外启动新解释器。每组 2 个初值、每项 4 次带动量的 SGD 更新，所有方案均独立对照 CPU 整批训练，核对逐步损失、验证损失、模型与优化器状态。允许最大差异为 `1e-5`。时序预测每批 7 个样本，GPT‑2 每批 5 条序列，四步有效目标数依次为 32、31、30、29。测试的是数值一致性，不能推出长训练收敛速度。

1. `control` 先各运行一次 CPU 串行、MPS 串行、独立并发、逐项联合。`pending` 从这份历史的独立副本比较自动执行和显式确认，另测固定 CPU 与 MPS。确认后的 `after_confirm` 只是又一次预览。该阶段的结果不回写对照历史。
2. 在原控制组追加一次逆序执行和两次固定设备训练，各设备累计有三条原始串行计时。时间偏移可能使前面的记录失效。
3. `test` 两组新种子使用相同的冻结历史副本，正序与逆序各一次。比较五种手动方案和自动执行。自动耗时差按每组 `100 × (自动时间 / 最快合格手动时间 − 1)` 计算，四组汇总中位数和最差值。

`wall_s` 从启动子进程量到退出，含解释器、依赖、规划、训练、核对和报告。`makespan_seconds` 从分工执行开始，包含回调内建模、设备首次使用、验证和必要的子进程。它不包含主进程启动和预先导入 PyTorch。串行任务的首项与第二项可由 `tasks` 的起止时刻分别检查，`series.startup_seconds` 单列工厂开销。首次任务可能涉及初始化，不能据此推断设备已预热。并发以回调重叠判定，未跟踪内核重叠。

共享字节码准备记在 `preparation.wall_s`，十个手动流程的收集费用按模型列在 `summary.manual_collection_seconds`。不能把已有历史条件下的差距当作从零开始的总体收益。基准对照专用的文件复制和历史快照复制在计时外。两个模型各只有两组正式对照，缺少 CUDA、物理多机和真实长任务结果。
