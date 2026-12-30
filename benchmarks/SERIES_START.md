# 从空历史开始调度一组变长训练

[项目首页](../README.md#从空历史开始选设备) · [Python 接口](../EXPERIMENT_GUIDE.md#用实际任务积累串行计时) · [示例](../examples/start_series.py) · [对照脚本](compare_series_start.py)

## 从一批真实任务开始

如果知道应该用哪个设备，直接指定即可。要在一系列同类工作中积累计时，可显式选择 `learn`。每个命令只提交两个种子，按顺序在同一设备上训练。两项工作独立初始化，使用同一套数据与质量标准。以下命令从解压的 dev50 源码目录运行。安装 wheel 时依赖项可能需要联网，示例使用本地合成数据。

```sh
python -m pip install "../forest_p-0.5.0.dev50-py3-none-any.whl[torch]"
python examples/start_series.py --history-dir ./cpu-times --seeds 17 18 --remaining 3
python examples/start_series.py --history-dir ./cpu-times --seeds 17 18 --remaining 3 --mode learn
python examples/start_series.py --history-dir ./cpu-times --seeds 19 20 --remaining 2 --mode learn
python examples/start_series.py --history-dir ./cpu-times --seeds 21 22 --remaining 1 --mode learn
```

默认 `inspect` 不训练、不创建历史目录。`--remaining` 含当前批，只有执行任务后才减少。每批重新规划。`decision.spec.resource` 表示建议使用的设备。运行后看 `report.quality_ok` 和 `report.history.status`。一批训练成功但计时未能入库时，不要为了补历史重新提交已经完成的任务。示例没有跨命令去重或续训功能。需要断点时请用[按种子恢复](LOCAL_SERIES.md)。

在有 MPS 的 Mac 上，可以在新目录中用以下命令比较 CPU 和 MPS。首选 MPS 时将顺序写为 `--devices mps cpu`。CUDA 设备写作 `cuda:0`，当前交付无 CUDA 实测。

```sh
python examples/start_series.py --devices cpu mps --history-dir ./both --seeds 31 32 --remaining 4 --mode learn
python examples/start_series.py --devices cpu mps --history-dir ./both --seeds 33 34 --remaining 3 --mode learn
python examples/start_series.py --devices cpu mps --history-dir ./both --seeds 35 36 --remaining 2 --mode learn
python examples/start_series.py --devices cpu mps --history-dir ./both --seeds 37 38 --remaining 1 --mode learn
```

同一设备列表下也可用 `--mode fixed --fixed cpu` 指定 CPU，产生一条可供后续使用的整组记录。涉及数据、加载方式、可用内存或系统负载变化时请更新 `--environment`。示例把脚本摘要、设备集合、线程数、步数、序列长度、全局批量和微批设置放入工作负载标识。设备优先顺序和种子值不决定工作量，允许共享同一环境下的记录。

## 如何读决策

| `decision.action` | 何时发生 | 本批做什么 |
| --- | --- | --- |
| `first` | 没有获准计划和待确认记录 | 选择声明顺序中首个可用、未测的设备 |
| `compare` | 有待确认记录，无获准计划，还有未测候选且至少剩三批 | 选下一个可用的未测候选，给后续确认和复用保留机会 |
| `confirm` | 只缺一条稳定记录，达到确认条件 | 在建议设备完成本批，下一批重新检查资格 |
| `execute` | 有合格计划且当前没有更值得确认的候选 | 执行计划指定的方案 |
| `unavailable` | 无可用分工，或历史不可读等 | 停止并返回诊断。`learn` 以非零状态退出 |

比较的是整组工作从进入执行器到退出的时间。计时相对原有窗口中位数变化超过 15% 时重新积累，最多保留最近五次可比计时，至少两次合格才允许按串行历史定价。有已选方案时，只在至少剩两批且待确认耗时的 115% 仍严格低于当前估价的 95% 时建议确认。5% 是本例的默认最低收益。确认成功后可能还没有两条相容的记录。对更慢的设备进行实际探索会增加等待时间。

## 如何复核交付数据

以下为 dev48 历史结果。请在 dev50 解压后的源码目录运行。上一级应有 `VALIDATION.json`。下列命令只需 Python 标准库。选择尚未存在的输出文件名。

```sh
python -B -S - <<'PY'
import json
from pathlib import Path
data = json.loads(Path("../VALIDATION.json").read_bytes())["examples"]
for key, name in (("series_start", "start.json"), ("cycle_resume_dev48", "resume.json")):
    with Path(name).open("x", encoding="utf-8") as stream:
        json.dump(data[key], stream, allow_nan=False)
PY
python -B -S benchmarks/compare_series_start.py --check start.json
python -B -S benchmarks/check_cycle_resume.py --check resume.json
```

在支持 MPS 的 Mac 上重新采集完整对照时，需要与验收环境匹配的 `hf` 安装。报告会同时记录 PyTorch、Transformers 版本，变长解码器自身只依赖 PyTorch。失败时会尽量保留已完成的部分，`--check` 拒绝不完整结果。

```sh
python -m pip install "../forest_p-0.5.0.dev50-py3-none-any.whl[hf]"
python -B benchmarks/compare_series_start.py --output fresh-start.json
python -B -S benchmarks/compare_series_start.py --check fresh-start.json
```

## 比较的工作量

两层、宽度 128 的因果 Transformer，4 个注意力头，FP32，带动量的 SGD。长度按下表循环，行尾有数量不同的无效目标。每个种子训练 16 步。每项均从相同初值独立重跑 CPU 整批训练，核对逐步损失、有效目标、权重、优化器状态和固定验证批次。最大绝对误差容许值为 0.0002。整批参照检查所需时间也计入每项任务。

| 负载 | 长度周期 | 批量 | 微批上限 | 种子 |
| --- | --- | --- | --- | --- |
| 短序列 | 8、16、12 | 5 | 3 | 48101 至 48112 |
| 长序列 | 160、224、192、256 | 32 | 32 | 48201 至 48212 |

每种负载连续提交六批，每批两个新种子，交错运行固定 CPU、固定 MPS、先 CPU 的学习路径和先 MPS 的学习路径。每种负载的四条路径各自使用新的历史目录。首批开始前没有设备计时，每次都启动独立解释器。每条学习路径只执行用户提交的这十二项训练，不加专用试跑。整个对照有 48 个命令、96 项训练。不同策略为对照而重复训练相同种子，不能将整个对照的总成本视为单条路径的成本。

主指标是六批命令总耗时相对同负载累计最快固定设备的差距。按 `100 × (学习路径总时间 / 最快固定总时间 − 1)` 计算，正值表示较慢。逐批差距使用当批最快固定设备，单列报告。比较包含启动、加载、规划、执行、CPU 参照、记录和退出，外部脚本复制与共享字节码准备单列。整组执行时间见 `makespan_seconds`，单种子执行与核对用时见 `run_seconds` 和 `check_seconds`。首个种子和第二个种子的差距可帮助定位首次设备使用成本，无法排除系统调度、缓存和温度影响。

两种负载还同时改变了批量和微批，无法单独归因于序列长度。本次不评估单模型联合、跨机传输、长程收敛或实际用户数据。要比较独立并发与联合执行，见[上一轮调度测试](SEED_SCHEDULING.md)。
