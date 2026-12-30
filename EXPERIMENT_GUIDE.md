# 规划一组实验与复用计时

[回到项目首页](README.md) · [运行两个小型 Transformer 实验](README.md#复用实验记录) · [编写训练回调](README.md#多个实验如何分配) · [实测对照](benchmarks/EXPERIMENT_VALIDATION.md)

本指南用整组实验从启动到全部完成的时间比较单设备串行、多设备联合训练以及各设备独立运行不同实验。以下命令都从源码包根目录运行。基础安装可查看历史。执行示例需安装 `.[torch]`，检查本机 CPU 负载另需 `load`，Qwen 微调需 `lora` 和本地模型。

## 按问题查找

- [记录与规划](#记录与规划)
- [直接复用整组计时](#直接复用整组计时)
- [用双 Mac 的真实训练建立分工历史](#用双-mac-的真实训练建立分工历史)
- [用下一组任务确认计时](#用下一组任务确认计时)
- [把同进程串行加入调度](#把同进程串行加入调度)
- [比较多台设备上的串行方案](#比较多台设备上的串行方案)
- [用实际任务积累串行计时](#用实际任务积累串行计时)
- [估算历史采集成本](#估算历史采集成本)
- [先看哪些记录可用](#先看哪些记录可用)
- [历史不足时使用指定的备用分工](#历史不足时使用指定的备用分工)
- [按负载分开记录所有设备](#按负载分开记录所有设备)
- [一组实验中途变忙时](#一组实验中途变忙时)
- [如何判断预测的可靠性](#如何判断预测的可靠性)
- [提交前检查缺少哪些计时](#提交前检查缺少哪些计时)

## 记录与规划

在自己的脚本中，使用 `forest_p.experiments.ExperimentHistory(directory, workload, environment)`。同一类实验用固定任务名，`workload` 包含模型、数据、预算、微批、重试策略和质量标准的版本，`environment` 标明硬件、链路和负载。训练回调的用法见[编写训练回调](README.md#多个实验如何分配)。

1. 用 `history.run(assignments, run)` 执行手动分配的任务。示例中的分工相当于 `{"short": ("cpu",), "standard": ("mps",)}`。相同资源组依次运行，互不重叠的资源组同时启动。部分重叠的任务分批提交。
2. 用 `history.plan(jobs)` 查询可行分工，候选写成 `RunEstimate(("mps",))` 即可请求历史单项耗时。默认要求单项证据齐全、分工一致且有并发计时。已有相同分工的多次成功记录时，可选择[直接复用整组计时](#直接复用整组计时)。只测过并发无法推算独跑速度。无合格计划时查看 `missing_tasks` 和 `history.observations`，可继续手动运行。
3. 用 `history.execute(plan, run)` 重新核对环境和记录后执行。实际耗时会写回本地。若计划过期或记录已更新，先重新规划。两种执行入口各自接受 `max_retries`，默认均为零。历史中的重试次数只用于解释成本。

如果规划器与 CPU 任务运行在同一台主机，可以用 `ExperimentHistory(directory, workload, environment, cpu_resources=("cpu",))` 声明本机 CPU 资源名。启用检查时先安装 `.[torch,load]`，[入门命令](README.md#复用实验记录)从采集到自动执行都加上 `--check-cpu-load`，受检记录单独保存。资源名是调用方提供的标签，不能据此探测远程服务器。

负载未确认轻载时，规划器暂停采用涉及这些资源的历史单项和并发计时。其他资源的历史和显式估计仍可使用。若原计划包含 CPU 且执行前从轻载变为非轻载，`execute` 在启动回调前拒绝旧计划。此时重新调用 `plan`，缺少可行计划时可用 `run` 指定分工。执行前后任一读数不合格时，本次结果仍会返回，历史写入数为零。参见 `history.cpu_load` 与 `history.status`。

## 直接复用整组计时

如果日常工作中已经多次让 CPU 跑短任务、MPS 跑长任务，可以直接使用相同分工的总耗时。以下示例假设已有两次 `--mode pair` 或明确允许的备用并发记录。检查时用与记录时相同的示例、历史目录、设备和负载选项。第一条命令只读，第二条只在有合格方案时提交一组实际任务。

```sh
python examples/experiment_history.py --device mps --mode inspect --reuse-pair
python examples/experiment_history.py --device mps --mode auto --reuse-pair
```

没有历史又确实需要跑这两项任务时，可用 `--mode pair` 明确指定分工，或在 `--mode auto` 下显式加 `--fallback pair` 允许缺少计划时使用它。`--reuse-pair` 本身不启动额外采集，也不允许自动补位。[同进程示例](examples/experiment_series.py)也支持 `--reuse-pair`，可在已有并发和同进程记录时直接比较，并使用 `--baseline series` 测算成本。两个示例各自维护历史。

```python
from forest_p.experiments import RunEstimate

jobs = {"short": [RunEstimate(("cpu",)), RunEstimate(("mps",))],
        "standard": [RunEstimate(("mps",))]}
pair = {"short": ("cpu",), "standard": ("mps",)}
plan = history.plan(jobs, reuse_batches=[pair], diagnose=True)
print(plan["selected"], plan["history"]["coverage"])
```

`reuse_batches` 仅对明确列出的完整分工生效。每组必须覆盖全部任务且资源互斥，必须有至少两次近期、稳定、通过质量检查且执行时间重叠的记录。即使单项耗时齐全，列出的整组仍要求两次。历史分档、单项失败、设备禁用、强制分工和并发上限仍然生效。旧的 `inspect_batches` 只检查覆盖率，不开启整组复用。

`coverage` 中 `whole_batch=true` 表示已允许按整组评估。`eligible=true` 时，即使成员单独执行的耗时仍为 `missing_duration`，也可以使用整组实测值。该记录不能用来推算单独运行、只运行其中一部分或换设备后的耗时。只有一个合格方案时，能够执行也不代表它优于尚未测量的其他分工。

## 用双 Mac 的真实训练建立分工历史

[Qwen 交付示例](examples/qwen_deliver.py)把备用分工、确认和历史执行串在一起。首次显式开启 `learn` 且至少还要做三批任务时，可用 `execute_fallback` 跑第一批分工。一次合格记录只允许用下一批确认。满足条件后用 `confirm_batch` 交付第二批，再次规划时才可能由 `execute` 复用。每次只执行调用者要求的一批，未使用对照结果给未测方案定价。机器缺席、耗时漂移或质量失败时，先查看计划与回执。

[从空历史到八份适配器](benchmarks/QWEN_COLD.md)含完整命令和四批实测。这个启动策略由示例显式启用，安装包原有的 `plan` 和 `execute` 保留原行为。

## 用下一组任务确认计时

如果只有一次成功记录，或最近一次执行耗时相对历史中位数的变化超过 15%，规划器会等待另一条稳定记录。在你本来就要继续运行同样分工的前提下，可以将下一组任务用于确认。保持相同的历史目录和负载设置。

```sh
python examples/experiment_series.py --device mps --mode inspect --reuse-pair
```

检查 `confirmation`。若为 `null`，当前没有可以确认的完整分工。若有结果，`compatible_seconds` 是下一次执行耗时与已有记录相容的区间，`median_seconds` 是两条相容记录的中位数范围。只考虑执行器用时，不含外层命令启动和规划。若 `can_beat_selected=false`，即使取该区间的最低值，中位数也无法低于当前计划的点估计。若为 `true`，仍需考虑切换门槛、不确定性及实际波动。没有合格对照时该值为 `null`。

确认有这批工作要做时再运行下列命令。第一条将 CPU 分给短项、MPS 分给长项，各跑一次。第二条只检查结果。

```sh
python examples/experiment_series.py --device mps --mode confirm --reuse-pair
python examples/experiment_series.py --device mps --mode inspect --reuse-pair
```

`experiment_history.py` 也支持同样的选项。两个示例各用自己的历史库。命令行每次都会重新规划。需要严格绑定检查时看到的计划时，在已有程序中传入同一份 `plan`，使用与 `reuse_batches` 完全一致的 `pair`。

```python
from forest_p.experiments import batch_confirmation

advice = batch_confirmation(plan, pair)
if advice is not None and pair_already_requested:
    result = history.confirm_batch(plan, pair, run)
```

`pair_already_requested` 表示调用方已决定提交该分工。显式确认只执行这批工作，无自动重试，也不会再执行原建议。历史变更、计划过期或提交前受检负载变档会阻止执行。如果再次漂移、没有真正重叠、质量不合格或没有写入，请重新查阅 `coverage`。记录写入成功也可能仍需确认。`auto` 不会为补齐记录而启动任务。

## 把同进程串行加入调度

两个独立作业使用相同设备、同一基座，而且每次都能重置模型、优化器、随机状态和数据游标时，可以按顺序在一个进程内完成。调度器把启动、两项训练和清理合并计时。它不会用第二项的热启动时间估计单独运行这项作业的成本。

[原生 Transformer 示例](examples/experiment_series.py)默认只查看记录，无需下载数据。以下命令在已安装 `.[torch]` 的源码目录执行。`primary` 会为每个任务启动独立进程，`series` 在当前解释器中依次训练。只在确实需要跑这些实验时才采集计时。

```sh
python examples/experiment_series.py --mode inspect
python examples/experiment_series.py --mode primary
python examples/experiment_series.py --mode series
python examples/experiment_series.py --mode series
python examples/experiment_series.py --mode auto --max-concurrent 1
```

`inspect` 的 `series.samples` 是近期稳定样本数，`series.needed` 为还需几次同条件记录。连续两次合格且耗时稳定后，`series` 才能参与自动比较。新耗时比历史中位数偏离超过 15% 会重新计数。没有可选计划时，这个示例在训练前退出。示例只计进入回调后的执行时间，命令行启动成本需另计。要测包括创建子进程在内的时间，见 [Qwen 调度实测](benchmarks/SCHEDULING_VALIDATION.md)。

自己的脚本可以用 `SeriesSpec` 声明有序任务和基座版本。下例沿用示例的 `history`、`jobs`、`fresh.train` 与 `open_series`，`base` 应随权重和加载方式变化。训练数据、步数、质量标准和回调版本写入 `workload`，设备或网络变化更新 `environment`。

```python
from forest_p.experiments import SeriesSpec

spec = SeriesSpec(tasks=("short", "standard"), resource="cpu", base=base)
plan = history.plan(jobs, series=spec, max_concurrent=1)
if plan["selected"] is not None:
    report = history.execute(plan, fresh.train, open_series=open_series)
```

- 明确指定同进程串行时使用 `history.run_series(spec, open_series)`。`open_series(spec)` 返回上下文管理器，进入后得到 `run(task, resources, attempt)`，每项必须返回带布尔值 `quality_ok` 的字典。管理器负责初始化、隔离和清理。顺序、设备、基座或负载档位不同的历史不能混用。
- 任务出错或质量不合格就停止，保留已完成的报告，后续任务标为 `not_started`。关闭失败也视为整组失败。执行器不自动重试或更换分工。若回调已写出模型，重新提交前应核对产物。该接口不负责跨进程重启后的去重。
- `max_concurrent=1` 限制同时运行的独立任务数，适用于历史计划及备用分工。单项任务仍可占用多个设备。它不限制显存字节数。显式分配的 `history.run` 直接执行调用者给出的分工。
- 需要区分轻载和繁忙历史时，创建 `ExperimentHistory` 时传入 `cpu_resources=("cpu",), separate_cpu_load=True`。整组只在进入和退出时采样。执行前档位变化会拒绝旧计划，执行后档位不一致时返回结果，舍弃计时。只配置了 `cpu_resources` 且未分档时，整组序列要求轻载，即使指定的训练设备为 MPS。这项限制也考虑到同进程初始化和加载会使用 CPU。

## 比较多台设备上的串行方案

[调度示例](examples/schedule_seeds.py)演示了同机 CPU 与 MPS 如何分配两个种子。示例可[只用 CPU 运行](benchmarks/SEED_SCHEDULING.md#从真实任务开始)。接入自己的训练时，准备 `make_job()`、`check(job, result)` 和常规分工的 `submit(task, resources, attempt)`。前者应返回一个全新的 `TrainingJob`，质量检查应返回包含 `quality_ok=True` 的有限 JSON 对象。下例假定设备是本机 CPU 和 MPS，两个种子的工作量相同。

```python
from forest_p.experiments import ExperimentHistory, RunEstimate, SeedSeries, series_confirmation

history = ExperimentHistory("./times", "forecast-data-v2-four-steps-check-v1", "m5-1thread-v1")
runner = SeedSeries({"a": 17, "b": 18}, make_job, check, base="forecast-weights-v1-load-v1")
groups = [("cpu",), ("mps",), ("cpu", "mps")]
jobs = {task: [RunEstimate(g) for g in groups] for task in runner.seeds}
specs = [runner.spec("cpu"), runner.spec("mps")]
pair = {"a": ("mps",), "b": ("cpu",)}
plan = history.plan(jobs, series=specs, reuse_batches=[pair], diagnose=True)
print(plan["selected"], plan["history"]["series_candidates"], series_confirmation(plan))
```

选择下面**一种**动作提交这一批任务。不要把确认、手动记录和自动执行依次用于同一批真实任务。

- 第一次指定 CPU，调用 `history.run_series(specs[0], runner.open_series)`。指定 MPS 使用 `specs[1]`。并发记录使用 `history.run(pair, submit)`，独立 PyTorch 任务应隔离全局随机状态。
- 有可用计划时，调用 `history.execute(plan, submit, open_series=runner.open_series)`。选中串行时仅调用 `open_series`。`series` 也兼容原有的单个 `SeriesSpec`，传列表或元组时必须非空、不得重复。多候选的 `history.series_candidates` 给出每个计时窗口和拒绝原因，`history.series` 保存用于比较的那一项。同价按声明顺序。`plans.series` 为空时不能自动采用串行。
- 只有 `series_confirmation(plan)` 返回建议时，才可主动调用 `history.confirm_series(plan, runner.open_series)`。它复核原计划、历史和负载，然后仅跑建议的一组任务。无自动重试、无额外试跑。计划变更或过期后需重新查看。用同一份历史为下一批新种子重新生成计划，再看是否有足够的稳定记录。

**什么情况下会建议确认？** 自动规划时，一项串行方案只缺一条稳定记录，且已测一次，才会进入比较。如果已有计划，前次耗时的 115% 仍须严格低于选中计划预估耗时乘以 `1 - min_gain`。多项满足时，先选单次耗时最短的方案。`compatible_seconds` 表示计时稳定的容许区间，实际用时可能超出这个范围。这个判断只涉及回调计时。自动路径不会因有建议而跳过原有的质量和样本门槛。

同一个 `SeedSeries` 适用于同一工厂、基座标识和任务顺序。每一项有独立的初始化和优化器，整组只记一条耗时。记录键用任务名、顺序、设备和基座区分方案。种子值不自动加入整组计时键。模型、输入、步数、质量检查、加载策略或种子间工作量不再可比时，请更新 `workload`、`base` 或 `environment`。目前只接收未配置断点的完整训练，恢复已有任务请用 [LocalTraining.run_seeds](benchmarks/LOCAL_SERIES.md)。

## 用实际任务积累串行计时

已有可靠计划时可以照常调用 `history.execute`。新环境没有足够的计时记录时，可以显式选择下面的方式。它沿用上节的 `history`、`jobs`、`specs`、`runner` 和 `submit`。每次为一批尚未执行的种子创建新的 `runner` 和计划，使用同一历史目录。

```python
from forest_p.experiments import series_start

remaining = 4  # 包括本批，共有四批可比工作
plan = history.plan(jobs, series=specs, reuse_batches=[pair])
advice = series_start(plan, remaining=remaining)
print(advice["action"], advice["spec"], advice["reason"])
if advice["action"] != "unavailable":
    report = history.execute_series_start(
        plan, submit, remaining=remaining, open_series=runner.open_series
    )
    print(report["quality_ok"], report["history"]["status"])
```

预览不启动训练。执行会复核计划、计时有效期、环境和负载，使用既定计划或显式探索一个候选，一次只运行当前这批任务。若常规单设备、独立并发或联合分工已获准，`execute` 动作仍可使用 `submit`，这时 `spec` 为空。若选中串行任务，使用 `open_series`。失败后不会自动换设备重试。

没有合格计划时，`specs` 的先后顺序决定先用哪个未测方案。已有一条待确认计时且至少剩三批时，可用本批比较下一个候选。只剩一两批时优先确认已测方案。已有合格计划时，只有待确认方案满足上节的收益门槛并且还有后续工作才会用于确认。`remaining` 必须是正整数，表示本次决策的工作量预期，不会后台创建队列。见[可运行示例和决策表](benchmarks/SERIES_START.md)。

## 估算历史采集成本

若有相同任务的计时，可先估算还有多少组实验值得复用。以下示例假设还要做 20 组，两项训练算一组，专门采集历史多花了 30 秒，每组另有 0.15 秒调度开销。这些数值由使用者提供。能从原计划就要完成的工作中取得计时时，额外采集成本填 0。

```sh
python examples/experiment_series.py --mode inspect --repetitions 20 --acquisition-seconds 30 --overhead-seconds 0.15
```

`inspect` 只读一次当前历史。即使使用 `--mode auto`，也只提交一组。Python 脚本可在上面的 `history.plan` 中加入 `payback=Payback(20, 30, overhead_seconds=0.15)`，从 `forest_p.experiments` 导入 `Payback`，读取 `plan["history"]["payback"]`。测算采用自动策略最终选择的方案，不影响调度。

- 默认基准 `single` 是让同一个设备依次执行所有任务的最快合格方案。平时已使用同进程串行的用户可改用 `--baseline series` 或 `baseline="series"`。没有可用计划、缺少基准、与基准相同或依赖手填耗时时，会返回原因，省略收益预测。
- `point.net_seconds` 是每组预计节省减去每组额外开销后，乘以重复次数，再扣除一次性采集成本。正数表示预计能节省时间。`break_even_repetitions` 是预计抵消成本所需的最少正整数次，持平时 `positive` 仍为假。每组没有节省或次数超出可表示范围时不返回回收次数。
- `limited` 表示至少一项只有一次可用计时。`measured` 要求双方各批次都有至少两次近期稳定计时，另给出 `conservative`，用基准各批最快值之和减去入选方案各批最慢值之和。它描述已观察到的波动，不保证未来收益。整批并发和同进程串行均只计一次。回调之外的额外启动、采样和调度时间需自行计入开销。
- `diagnose=True` 的 `diagnostics.placements` 按任务、设备、批次顺序和是否同进程归并相同分工。`strategies` 为空表示有合格的整组并发计时，但没有策略以该分工作为首选。清单也包括各策略返回的分工，不穷举局部批次的所有排列。

## 先看哪些记录可用

在已安装基础包的源码目录，可以先查看分工和历史。下面的命令只读记录，不启动训练，也不创建历史数据库。实际训练和检查时应使用相同的设备、解释器、目录和负载选项。

```sh
python examples/experiment_history.py --device mps --mode inspect
```

即使 `selected` 为空，仍会打印 `coverage`。例如一项短作业可以使用 CPU 或 MPS，一项长作业只允许用 MPS，业务代码可以这样查询。

```python
from forest_p.experiments import ExperimentHistory, RunEstimate

history = ExperimentHistory(".training/jobs", "copy-3-and-5-steps-v1", "local-mac")
jobs = {"short": [RunEstimate(("cpu",)), RunEstimate(("mps",))],
        "standard": [RunEstimate(("mps",))]}
pair = {"short": ("cpu",), "standard": ("mps",)}
plan = history.plan(jobs, inspect_batches=[pair])
for row in plan["history"]["coverage"]:
    print(row["assignments"], row["eligible"], row["needed"], row["blocked_by"], row["reason"])
```

- `inspect_batches=[]` 检查全部单项。传入并发分工列表时还会检查指定组合，任务和资源必须已经声明且能同时运行。检查范围不限制实际选项，也不穷举其他组合。省略参数可沿用原输出。
- `eligible` 表示可参加规划，`samples` 是当前可见的稳定记录数。`needed` 只计算这一行至少还缺几次稳定、合格的观测。例如默认模式下并发计时充足但 CPU 单项缺失时，仍可能出现 `needed=0` 且 `blocked_by=["short"]`。读数不确定、资源受限或无法判断时可能返回 `null`。显式给出的合格估计可以直接使用。
- `example_mode` 表示示例中哪种分工可以产生对应记录。可在原定实验恰好使用这种分工时积累计时。缺少记录不一定值得专门补跑。查看[七项不同种子的真实任务和两组后续对照](benchmarks/QUEUE_VALIDATION.md)。
- 指定 `history.run(pair, run, explain=True)`，或用 `history.execute(plan, run)` 执行带诊断的计划，查看 `report["history"]["outcomes"]`。每批记录计时是否被接纳、是否实际重叠以及哪些任务最终失败。启用负载分档后，还能看到在同档内写入时是否出现耗时突变。跨档、质量失败或没有真实交叠均不提供合格计时。历史只保存摘要与必要数值，过期或被淘汰后无法追溯每次缺失的原因。

## 历史不足时使用指定的备用分工

如果两个任务本来就要跑，可以先告诉引擎哪些固定分工可接受。省略 `--fallback` 时，`auto` 仍要求有合格计划。以下命令使用 `.[torch,load]` 和 MPS。第一条只查看，第二条会重新规划并在有可用方案时实际训练。

```sh
python examples/experiment_history.py --mode inspect --device mps --separate-cpu-load --fallback adaptive
python examples/experiment_history.py --mode auto --device mps --separate-cpu-load --fallback adaptive
```

| 选项 | 缺少正式计划时允许的分工 |
| --- | --- |
| `--fallback primary` | 主设备串行执行全部任务 |
| `--fallback pair` | CPU 跑短任务，主加速器同时跑长任务 |
| `--fallback adaptive` | 允许上述两种分工。需配合负载分档或批次间采样 |

任何选项下，已有合格计划都优先使用。备用分工只适用于用户明确允许的原定工作，不追加试跑。沿用上例的 `jobs` 和 `pair`，在代码中可先检查建议。

```python
history = ExperimentHistory(".training/jobs", "copy-3-and-5-steps-v1", "local-mac",
                            cpu_resources=("cpu",), separate_cpu_load=True)
primary = {task: ("mps",) for task in jobs}
plan = history.plan(jobs, fallbacks={"primary": primary, "pair": pair})
advice = plan["history"]["fallback"]
print(plan["selected"], advice["suggested"], advice["reason"], advice["candidates"])
```

有 `selected` 时调用 `history.execute(plan, run)`。只有它为空且认可 `suggested` 时才调用 `history.execute_fallback(plan, run)`。两者都会重新检查环境和历史。提交前档位变化会拒绝执行，重新规划后再决定。备用执行结果包含 `fallback.name` 和 `fallback.reason`，执行器标为 `assigned`。没有合格计划或建议时可等待、修改允许的分工，或手动调用 `run`。

- 每个备用分工都要覆盖全部任务，并使用相同资源组或互不重叠的资源组。显式排除、质量失败、禁用设备和指定资源仍生效。受检负载不确定、不可用或历史库不可读时不给建议。
- 可选分工中只有一个时使用该项。多个选择下，繁忙时优先避开本机 CPU。其余候选优先比较完整的同档实测成本。缺少完整成本且读数为轻载时优先并发，否则优先串行，同类按名称排序。这项偏好未经普遍验证，可能比手动方案慢。
- `observed_seconds` 只显示完整分工的已知成本，缺失时为 `null`。`unknown_batches` 是缺少成本的批次数。`may_fill` 列出成功执行可能补上的计时。并发实耗不能填补单跑计时。缺少单跑证据时，即使有并发记录，正式计划也不会据此放开并发。
- 检查 `quality_ok` 和 `failed_tasks`。历史只能排除当前档仍可见的失败。跨档失败可能没有写入，单跑耗时突变也会淘汰旧并发记录。需要持续停用的分工应从允许列表中去掉，或将相应的 `RunEstimate` 设为 `available=False`。

## 按负载分开记录所有设备

当 CPU 繁忙也会拖慢 GPU 任务时，可选用 `ExperimentHistory(directory, workload, environment, cpu_resources=("cpu",), separate_cpu_load=True)`。这会为本机所有任务分别记录轻载和繁忙时的执行耗时，并隔离未分档的旧记录。只在前后两次都属于同一明确档位时写入，跨档时返回 `cpu_load_changed`。读数不确定或不可用时跳过历史读写。即使计划仅使用加速器，执行前也会复查档位。手动 `run` 和显式估计仍可用。

以下示例需要 `.[torch,load]` 和 MPS。只有 `inspect` 命令不启动训练。可利用本来要做的实验积累计时。此处未指定备用分工，最后一步若没有可用计划，示例会在训练前退出。查看负载和缺失记录后，仍可指定 `--mode primary`。Qwen 对照脚本预设了串行回退。库的 `plan` 只提供选择结果，回退分工由调用者决定。

```sh
python examples/experiment_history.py --device mps --mode primary --separate-cpu-load
python examples/experiment_history.py --device mps --mode helper --separate-cpu-load
python examples/experiment_history.py --device mps --mode pair --separate-cpu-load
python examples/experiment_history.py --device mps --mode pair --separate-cpu-load
python examples/experiment_history.py --device mps --mode inspect --separate-cpu-load
python examples/experiment_history.py --device mps --mode auto --separate-cpu-load
```

## 一组实验中途变忙时

可将上面所有命令的 `--separate-cpu-load` 换成 `--sample-between-batches`。这个开关同时启用本机 CPU 检查与负载分档，默认关闭。不同采样方式的记录互相隔离。示例以脚本摘要区分版本，升级后请先用 `inspect` 检查当前版本的可用历史。

```sh
python examples/experiment_history.py --device mps --mode primary --sample-between-batches
python examples/experiment_history.py --device mps --mode inspect --sample-between-batches
```

在自己的训练脚本中使用 `ExperimentHistory(directory, workload, environment, cpu_resources=("cpu",), separate_cpu_load=True, sample_between_batches=True)`。这里的一批指同时执行的一组实验，和训练数据的批量大小无关。前一批全部结束后、下一批启动前读一次负载。并发任务内部和重试之间都不采样。采样不会改派已经提交的任务。

- 两批共享中间读数。若依次读到轻载、轻载、繁忙，就只写入第一批，`history.status` 为 `partial`。若读到繁忙、轻载、繁忙，两批都跳过。采样只能发现检查时的变化。整轮运行期间请保持父进程环境稳定，按任务调整线程数时可使用子进程。
- `history.cpu_load.between` 记录中间读数和时间区间。`history.batches` 统计已写入的批次数，包含用于让旧估计失效的失败记录。`history.outcomes` 逐批给出写入档位 `profile`、计时是否合格 `accepted` 和原因 `reason`。同一次提交跨档写入使用同一事务。
- 执行器实耗 `makespan_seconds` 包含中间采样。复用计时和方案比较不含这段开销，额外耗时见 `history.sampling_seconds`。只有一批时为零。评估短作业时还需计入规划、执行前后检查和历史写回。

## 如何判断预测的可靠性

启用负载分档时，并发分工需要至少两次同档、稳定、实际重叠的计时。默认还需各单项的合格估计，显式允许的整组复用可以省去缺少的单项计时。单项失败或耗时相对近期中位数变化超过 15% 后，相关旧并发记录失效。查看 `plan["history"]["forecast"]`。

| 状态 | 如何使用 |
| --- | --- |
| `missing` | 没有可行方案，无估时 |
| `provided` | 执行时间用到显式给出的估计，无实测范围 |
| `limited` | 有估时，至少一个执行批次只有一次稳定观测 |
| `measured` | 每批至少两次计时。`low_seconds` 和 `high_seconds` 分别累加各批最近至多五次稳定观测的最小值和最大值。未来实耗可能超出范围 |

`seconds` 估算各批实验的执行时间，不含规划、批次间采样和历史写回。自动候选与单设备基线均有实测范围时，只有候选上界比基线下界节省超过 `min_gain`（默认 5%）才自动切换。否则可能看到 `uncertain_gain`。手动分工不受此门槛限制。详见[分档对照、采集成本和限制](benchmarks/LOAD_PROFILES.md)。

历史数据库默认有效期为一小时，最多 2,048 条，记录摘要、时间、质量状态与重试次数。模型权重、训练文本、回调返回内容和异常消息不会写入数据库。当前版本自动区分主机、解释器、虚拟环境、依赖版本及部分线程和设备设置。更换模型、显卡、网络或业务负载时也应更新相应的版本标识。上次失败、测不到实际交叠或耗时突变时会限制复用。详见[失效规则与验证](benchmarks/HISTORY_VALIDATION.md#历史失效和使用限制)。

## 提交前检查缺少哪些计时

`inspect` 只读本机历史。下面两条命令可以比较一小时和十分钟有效期对相同记录的影响。使用与实际训练相同的设备、环境标识和负载选项。按负载分档时安装 `.[load]`，并为采集、检查和提交都加上 `--separate-cpu-load`。

```sh
python examples/experiment_series.py --mode inspect
python examples/experiment_series.py --mode inspect --max-age-seconds 600
```

在自己的脚本里给 `history.plan(jobs, diagnose=True)` 传入任务。需要查看同进程或并发方案时也传入 `series=spec` 或 `inspect_batches=[pair]`。检查 `plan["history"]["diagnostics"]`。两个示例的输出都把它放在顶层 `diagnostics`。

| 看到的结果 | 下一步 |
| --- | --- |
| `state` 为 `miss` | 当前环境和档位没有记录。先明确指定本来就要运行的任务 |
| `hit` 或 `partially_expired` | 仍有时限内的记录。看 `next_expiry_seconds` 了解最早还有多久过期。剩余 0 秒处在有效期边界，提交时会再查 |
| `expired` | 记录均已过期。`newest_age_seconds` 给出最近一条的年龄。按需要重新取得合格计时 |
| `clock_conflict` | 记录时间在未来或写入时间倒序。先核对系统时钟。该档自动复用和备用建议暂停 |
| `cpu_load_uncertain` 或 `cpu_load_unavailable` | 分档所需读数不确定或无法获取。检查负载、可选依赖与 CPU 计数器 |
| `unavailable` | 检查数据库权限、文件完整性和 SQLite 支持。读取失败时样本数未知 |

`measurements` 只列出当前可补的计时。`needed` 是该分工最少还需几份稳定样本。`example_mode` 是示例对应的运行方式，同一条 `--mode primary` 可以同时满足两个单项需求。默认先列出缺少的单项计时，补齐后再查看并发需求。启用整组复用时可同时看到并发需求，已合格的整组不依赖单项补测。用 `blocked_tasks`、`no_common_group` 和 `history.coverage` 检查质量失败、设备禁用、固定设备冲突和并发上限。若近期计时出现明显波动，`changed_assignments` 会列出仍只有一份新计时的分工。建议不会自动启动训练，也没有假设额外采集能够回本。

从 dev12 或更早版本升级后应重新生成旧计划。dev16 更新了两个调度示例，旧版脚本和安装包产生的历史会按不同环境或工作负载隔离。执行前会核对历史内容、记录身份、有效期和时间顺序。历史已变化、已过期或系统时钟回拨时，请重新规划。手动指定的 `history.run` 和 `history.run_series` 仍可使用。发生时间冲突后，新计时成功写入时只替换冲突档的缓存。详见[有效期和时钟回归](benchmarks/RECENCY_VALIDATION.md)。

