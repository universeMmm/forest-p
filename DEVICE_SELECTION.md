# 选择训练设备

[项目首页](README.md) · [安装与准备](README.md#安装与准备) · [只读预览](README.md#启动前预览设备和成本) · [核对累计耗时](README.md#核对多次训练有没有省时) · [实验分工](EXPERIMENT_GUIDE.md)

本文介绍在单项 PyTorch 训练中选择设备和复用历史。TinyDecoder 示例请先[准备语料](README.md#准备-tinydecoder-语料)，所有命令都从源码根目录运行。对自己的模型先用[通用入口](README.md#接入自己的训练脚本)验证整批结果。

| 遇到的情况 | 建议先做什么 |
| --- | --- |
| 第一次运行，只有几分钟 | [按训练预算选择设备](#按训练预算选择设备)，新建空缓存，先设置 `--probe-budget-seconds 0` |
| 已有同模型的历史 | [估算能否回本](#用历史判断试跑能否省时)，并查看[同长度的预测误差](README.md#用历史误差决定是否再次试跑)和[历史写入结果](#查看这次训练有没有写入历史) |
| 任务步数、长度变化 | [提前停止](#训练可能提前结束时) · [长任务](#长任务是否值得试跑) · [变长输入](#序列长度按周期变化时怎么选设备) |
| 启动和试跑太慢 | [快速比较本机设备](#同进程试跑的适用条件) · [单设备启动方式](#单设备是否需要独立进程) · [加速器优先](#保留加速器并调整试跑长度) · [减少导入耗时](#多次启动时减少导入耗时) · [提前结束试跑](#让试跑提前结束) |
| 缓存建议不可复现 | [多份校准一致性](#缓存和历史给出不同建议时) · [跨步数失败后的恢复](#跨步数失败后的恢复) |
| CPU 有竞争 | [启动时检查负载](#cpu-负载变化) · [训练中途变慢](#训练期间-cpu-变忙时) · [首批分片](#首批分片与训练接入) |

## 在自己的脚本中选择本地设备

已有 [TrainingJob](README.md#接入自己的训练脚本) 时可直接拿到模型、优化器、验证和选择记录。下面的示例给出同一个任务的一次手动运行和一次预览。两次使用相同的工作负载名和历史目录。

```python
options = dict(workload="forecast-data-v1-seed42", history_dir="./forecast-history")
manual = job.local(**options, device="cpu").run()
print(manual.selection.get("history_write"))

plan = job.local(**options, probe_budget_seconds=0, local_fallback="interval")
print(plan.preview()["source"])
result = plan.run()
print(result.selection["source"], result.report["devices"])
print(result.selection["explanation"]["actual"])
```

这里的手动运行有真实成本。只有当用户本来就要做这些训练时，再考虑复用历史。单次 CPU 记录不足以建立区间偏好，规则见[手动用时区间](#如何判断手动用时区间)。只训练一次时可以直接固定设备。

| 调用方式 | 适用场景 | 恢复方式 |
| --- | --- | --- |
| `job.run(device="cpu")` | 单设备基线，无设备选择报告 | 保留原来的 `Checkpoints` 配置和设备，设置 `resume=True` |
| `job.local(key).run()` | 单机只选一台设备，试跑与训练都在调用进程 | 沿用任务名和断点目录，省略 `device` 并设置 `resume=True` |
| `cluster.launch(...)` | 联合训练、隔离试跑或多机 | 保留原拓扑。需要缩减时显式指定并遵守[恢复限制](README.md#断点恢复) |

- `local` 使用本机 `localhost` 和临时 `FileStore`，无需设置端口。需要 PyTorch 的分布式 Store 支持。文件仅用于本次启动，断点、历史和缓存另存于指定目录。`preview()` 不打开 Store 或运行模型，可能读取断点、可比记录和本机负载。正式决定以返回的 `result.selection` 为准。
- 入口绑定当前作业的 `probe` 和 `steps`，固定 `inline_single=True` 和 `local_single_trials=True`。设备用 `device` 指定，禁止另传 `fixed_devices` 或 `fixed_ranks`。其余选择参数交给 `AutoDevices`，默认开启 `explain_selection`。同进程试跑要求工厂和批次可重放，避免写入调用方的共享状态。
- 给出 `checkpoint_dir` 后默认每步保存一次，`checkpoint_interval` 可调整间隔，结束时也会保存。已在作业中提供 `Checkpoints` 时保留其配置与任务名，不能再传目录或间隔。单设备恢复不会试跑，也不会按当前预算重选设备。缺少完整断点或设备不匹配时终止。`local_single_trials=True` 不能隐式恢复多设备组。

见[目录外实测方案](benchmarks/LOCAL_ENTRY.md)。预览、决策和训练阶段计时不能代表用户从启动到完成验证的全部耗时。

## 多种子训练怎样使用历史

同一份任务换初始化种子时，使用 [`plan.run_seeds`](README.md#在同一进程跑多个种子) 顺序训练。每次只在本机选一台设备。`preview_seeds` 读取当前快照，不能预知队列中先前任务会怎样改变设备状态或历史。

```python
options = dict(workload="forecast-series-v1", history_dir="./series-history")
plan = job.local(**options, local_fallback="interval", probe_budget_seconds=0)
seeds = [17, 18, 19]
print(plan.preview_seeds(seeds))
rows = plan.run_seeds(seeds, check=check)
for row in rows:
    print(row["seed"], row["devices"], row["selection"]["source"])
```

`check(job, result)` 需核实验证质量并返回含 `quality_ok=True` 的 JSON 字典。若本来就要做手动对照，使用相同的 `options` 和核对函数，调用 `job.local(**options, device="cpu").run_seeds(...)` 或指定可用加速器。变更数据顺序、模型、核对工作量或硬件相关设置时更新任务名。

- `plan.run()`、每次 `run_seeds` 的首项和后续项各用独立的历史与校准键。多种子任务还区分是否保存断点、保存间隔和是否省略冻结权重。首项不一定运行在全新进程中，后续项也可能第一次使用某台设备。
- 历史记录正式 worker 的实际时间，包括质量核对。进程启动和库导入在此计时之外，比较不同进程数量时应额外核对整组完成时间。`target_start_time` 是一次启动的绝对时刻，不适合重复使用，系列入口拒绝此选项。
- `local_fallback="interval"` 只决定回退设备。历史已足以直接采用时，记录可能为 `source="history"`。若不得不为推荐专门收集多组手动数据，建议先算清收集成本。已有任务适合手动指定设备时可以直接固定。见[复用计时协议](benchmarks/LOCAL_SERIES.md#计时对照)。

## 单设备是否需要独立进程

`AutoDevices` 与原生 Transformer 示例默认新建工作进程。显式设置 `AutoDevices(inline_single=True)` 或示例的 `--cluster --inline-single` 后，单台主机只选一个正式工作进程时才会在启动器内执行。仅使用此项时试跑仍用独立进程，多设备继续分进程运行。TinyDecoder 的自动选择示例沿用已有的同进程默认值，可以通过 `--spawn-single` 对照子进程。

先按[小模型对照](README.md#小模型先测-cpu)固定同一设备，排除选择差异。`--fixed-device` 支持 `cpu`、`mps` 或 `cuda:N`，与自动校准、复用和断点续训等选项互斥。要看不同长度的历史能否复用，可在新目录运行下列命令。短任务会支付校准成本，最后一条允许零预算回退。

```sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python examples/train_transformer.py --cluster --inline-single --trace-startup --timing-window-steps 512 --history-dir .training/inline-trial --steps 96 --seed 55741 --calibrate
python examples/train_transformer.py --cluster --inline-single --trace-startup --timing-window-steps 512 --history-dir .training/inline-trial --steps 96 --seed 55742 --calibrate
python examples/train_transformer.py --cluster --inline-single --trace-startup --timing-window-steps 512 --history-dir .training/inline-trial --steps 512 --seed 55751 --reuse-calibrations --probe-budget-seconds 0
```

- `--trace-startup` 仅用于实际训练。`startup.execution` 记录普通单机 `direct`、同进程 `inline` 或子进程 `spawn`。示例默认按本次总步数设置计时窗口。跨步数比较时像上面一样显式统一窗口宽度，并保持线程、设备和执行方式一致。
- 启用 `explain_selection=True` 后，若单机单工作进程的计时完整，`selection["explanation"]["execution"]` 给出 `mode` 和三段耗时。`dispatch_seconds` 包含派发及子进程导入，`callback_seconds` 包括工作回调内的训练、验证和结果写出，`return_seconds` 计至启动器确认工作完成。三段合计为 `actual.elapsed_seconds`，选择另计。端到端耗时另含启动器导入、后续报告和退出。多机或多工作进程不作此拆分。
- 调用者的线程设置、全局状态和精度可能影响同进程训练。`TrainingJob` 管理自己的随机状态、梯度和验证模式，任意回调对进程的其他改动仍由调用方负责。需隔离自定义回调时保留子进程。不要假设试跑能继承外层自动混合精度，在模型工厂或损失函数显式统一精度，并把有关配置记入 `workload`。
- dev37 将单机同进程的默认 dtype、浮点矩阵乘法精度、自动混合精度缓存开关及已启用设备的精度纳入历史与缓存标识。无法读取时使用缺省标识。旧同进程记录会失效，切换执行模式时也要分别积累记录。先[比较完整耗时](benchmarks/SINGLE_LAUNCH.md)，确认额外校准是否值得。

## 同进程试跑的适用条件

`--local-single-trials` 适合能在单个设备上完成的任务。它自动启用 `--inline-single`。原生 Transformer 的[两条运行命令](README.md#在本机快速比较单设备)演示了首次训练与复用。接入自己的脚本时，通过同一个标准 `TrainingJob` 实例创建策略和正式回调。

```python
from forest_p.cluster import AutoDevices, launch

def train(ctx, job):
    result = job.run(ctx)
    if ctx.rank == 0:
        print(result.validation)

def run_local(job, workload, prefix):
    policy = AutoDevices(
        job.probe, steps=job.steps, workload=workload,
        inline_single=True, local_single_trials=True,
        probe_budget_seconds=1.0, explain_selection=True,
        cache_dir=".training/local-cache", history_dir=".training/local-history",
    )
    return launch(train, args=(job,), prefix=prefix, device_selection=policy)
```

- 只支持单机、绑定的标准 `TrainingJob.probe` 和一致的总步数。`workload` 需标明模型、数据、精度、优化器、线程和其他影响耗时的设置。每次 `launch` 请用新的 `prefix`。外层调用仍应放在主程序入口保护中。
- 自动搜索只保留单设备，`accelerator_primary=True` 仍会排除 CPU 主设备。只有一个可选设备时直接运行。显式选择和符合条件的断点恢复优先，恢复沿用断点设备。若恢复的是多设备任务，仍会启用多个工作进程。
- 候选各自重建临时模型、优化器和调度器，沿用现有试跑步数限制、负载检查和计时规则。默认每候选 4 个更新。两个候选共 8 步，单次 128 步任务可能因不足以摊销而跳过。真实运行可用 `--trace-startup` 和正的秒预算查看 `probe_timing[].execution` 及 `trial_plan`。实际执行的试跑数看 `completed_candidates`，`probe_steps` 是计划更新数。超过软预算而只测完部分候选时不会保存残缺的校准缓存。
- 运行时恢复受管理的随机流、梯度上下文、PyTorch 线程数、默认浮点类型及浮点矩阵乘法精度。模型工厂必须每次新建独立对象，数据应按步和区间回放。不要在试跑回调里消耗共享迭代器、修改外部模型或写文件。不要与其他训练并发改动同一进程的状态。自定义回调或依赖子进程隔离时保留默认设置。
- 如果只想限制候选数量，可以单独使用 `--max-candidates 2`。上限至少为 2 且不能少于合格单设备数。即使候选相同，独立进程试跑与同进程试跑的缓存和历史仍隔离。

### 改变本机试跑顺序和停止条件

在上面的 `AutoDevices` 配置里可加入 `local_trial_order="cpu_first"` 和 `selection_target_seconds=2.0`，也可单独指定其中一项。两项只用于本机单设备试跑，默认值分别为 `"registered"` 与 `None`。切换顺序可能改变首次初始化成本，完整缓存与历史按顺序隔离。正式比较仍按原候选顺序处理平局，手动选择、断点设备、零预算回退及候选集合保持原规则。

仅在正常策略允许新试跑且仍有未测候选时，选择器才检查时间目标。先按当前任务预计步数推算刚完成的候选耗时，包括初始化、首步、后续更新与额外根节点费用。再加已用的选择时间和波动余量。普通序列的余量为预热后步耗时的绝对中位差乘以剩余步数，周期序列按各类步骤分别计算。估值不超过目标且试跑没有达到秒预算时，可以提前接受当前设备。最后一个候选完成后始终做全量比较。强制校准 `--calibrate` 不提前接受，已有历史和缓存可以让任务直接启动。目标不放宽负载检查或预算限制。

[命令行示例](README.md#按时间目标提前结束试跑)自动打开选择说明。`plan.target.checks` 记录每次估计，`accept` 表示接受，`continue` 表示继续，`over_budget` 表示已用完试跑预算。提前接受后 `source=target`，完整候选评分为空。只有正式运行成功且实际步数与预计一致时，才能用 `explanation.target.within_target` 判断是否达标。核算包含选择、正式执行与额外根节点费用，回调中的验证和保存也会耗时。估计可能漏掉这部分开销。未开启启动计费时，导入时间也在目标之外。全程耗时请另用进程外计时。正在运行的候选不会被强行中断，先测 CPU 也可能低估下一个加速器的启动费用。

### 按设备核算试跑和启动时间

dev40 增加三个独立选项。它们只作用于本机单设备试跑。已有的手动设备、恢复、有效缓存、合格历史、零预算和默认评分顺序仍按原规则执行。对应的[命令行示例](README.md#按时间目标提前结束试跑)和[完整对照协议](benchmarks/LOCAL_BUDGET.md)说明了外层计时范围。

| Python 选项 | 示例脚本 | 使用条件 |
| --- | --- | --- |
| `target_start_time=started` | `--target-include-startup` | 先在本进程用 `time.perf_counter()` 记录 `started`。需要 `selection_target_seconds`，不要传系统日期或另一台机器的时间 |
| `local_probe_reserves=(("mps", 0.20),)` | `--local-probe-reserve mps=0.20` | 需要 `guard_probe_budget=True` 和秒预算。可为不同的 `cpu`、`mps`、`cuda:N` 分别提供正数 |
| `local_budget_history=True` | `--local-budget-history` | 需要 `history_dir`，并启用时间目标或预算预测。两者可一起使用 |

**启动费用**只加到目标时间，不扣减试跑预算。`target.startup_seconds` 给出从指定起点到进入设备选择的时长。若还启用 CPU 负载检查，候选初步符合目标时，先复查负载再计算是否还来得及。状态异常记作 `load`，若因此多花的时间使目标落空，则继续比较或按剩余预算回退。同一候选不会重复进行末次检查。正式执行中的保存和验证会计入实际用时，探针可能低估这些成本。

**设备试跑预算**使用 `local_budget.candidates` 中的 `reserve_seconds`。历史来源只接收新鲜的完整比较，每个设备分别计算初始化加所有实测步耗时。最近五个样本中取最新值与“中位数加绝对中位差”的较大值，再与显式预留取大。没有该设备的计时时，沿用已完成候选的最短耗时。首个没有参考值的候选仍可启动。`budget_guard.method=local_candidates` 时，`local_budget.scope=remaining` 表示为所有待测设备估时，`next` 表示正常时间目标允许提前接受，只需判断下一个设备。请求强制校准时仍估算全部剩余候选。试跑过慢时不能中断正在执行的更新。

**历史对时间目标的影响**只会提高当前设备的预计耗时。取同设备、同目标步数、成功试跑后又实际运行的最近五次正式用时。至少两次才启用下限。`worker_floor_seconds` 是最新值与“中位数加绝对中位差”的较大值。将该下限与当前探针估计加波动余量取大，再加外部根节点费用、已用选择时间和可选的启动时间。每项只计一次。这个下限不参与候选排名，不会让一个原本不合格的设备入选。只测了部分候选的成功记录不能增加独立票数，也不能恢复失效的缓存。

从同一时间点的历史快照计算这些依据。配置、执行顺序、过期、失败、时钟和漂移检查继续有效。已有两次以上完整历史时，试跑的预计收益不足仍可能导致选择器直接启动。若只希望使用已验证的重复完整校准，请看后文的 `--reuse-calibrations`。

### 预算不足时用哪台设备

在同一台主机上使用 `TrainingJob.probe`，并开启 `inline_single=True, local_single_trials=True`。默认回退沿用原规则，优先合格的加速器。dev41 新增两项可独立启用的选择。

**选择回退设备**。在 `AutoDevices` 里传 `local_fallback="auto"` 和 `history_dir`，即可复用已有的独立手动训练。运行过固定设备的脚本需使用相同的训练标识、环境、步数和计时设置。示例的 `--trace-startup` 会启用训练计时窗口。保持 `--timing-window-steps` 一致，避免把计时方式不同的任务混在一起。

1. 每台合格设备都需要至少两次同长度的单机手动正式运行。只取最近五次，时间从正式工作进程开始到结束。样本的开始时间也必须在有效期内。完整试跑后的热执行、提前接受和自动回退都不能充当手动样本。
2. 比较中位数最快的设备与每个对手。中位数差和最近两次中的最小优势都要超过门槛。最小优势取对手最近两次中较短的用时，减去优选设备最近两次中较长的用时。门槛取两者绝对中位差之和与 `min_gain × (对手中位数 + 根节点费用)` 中的较大值。
3. 样本不足时，`auto` 保留原顺序。也可把 `auto` 换成设备名，例如 `cpu`。只有设备合格且没有相反证据时才采用偏好。过期记录不参与比较。控制组齐全但结果接近、历史失效或严格校准策略生效时，保留原回退方式。

查看 `plan.local_fallback`。其中 `default_ranks` 表示原回退设备，`selected_ranks` 表示现在的回退设备，`controls` 列出手动样本统计。采用正式历史或完整比较时，最终设备另见顶层 `selected_ranks`。按历史收益判断是否值得试跑时，也使用实际回退设备作为基线。常见原因如下。

| `reason` | 含义 |
| --- | --- |
| `manual_controls` | 各设备手动记录充分，最近两次和中位数都支持这一选择 |
| `device_hint` | 手动记录不足，采用指定偏好 |
| `insufficient_controls`、`uncertain_controls` | 缺少对照，或收益没有超过门槛 |
| `contrary_training_times` | 同长度实耗与偏好冲突，或连续两次复用慢于参照 |
| `device_unavailable` | 候选中没有指定的设备 |

例如，在配有 MPS 的 Mac 上，本来就要用两个种子对比 CPU 和 MPS 时，可把四次手动训练写入同一目录。最后一条命令只预览，不会执行第五次训练。预览也不会为首选设备投票。单独运行 `--device` 不写入这些记录。

```sh
for seed in 163 164; do
  for device in cpu mps; do
    python examples/train_transformer.py --cluster --local-single-trials --fixed-device "$device" --steps 192 --seed "$seed" --history-dir .training/local --timing-window-steps 192
  done
done
python examples/train_transformer.py --cluster --local-single-trials --steps 192 --history-dir .training/local --timing-window-steps 192 --local-fallback auto --probe-budget-seconds 0 --preview-devices
```

**只试一个备选设备**。两台合格设备时可传 `local_trial_order="challenge"` 和 `selection_target_seconds`。仍以完整的正式历史、缓存或显式要求复用的校准为先。确需试跑时，只对回退设备以外的那一台做一次试跑。保留相同的冷步、热步和波动余量。可以在 `plan.challenge_ranks` 核对。单台设备直接运行，超过两台请使用常规顺序。不能同时强制完整校准。

- 预估达标且试跑预算未用尽时，`source=target`。未达标时，`source=budget` 且 `reason=challenge_target_missed`。时间已经用尽时，原因是 `seconds_budget_exhausted`。零预算或步数不足时沿用相应的预检原因。手动指定、断点设备和负载检查仍然优先。
- 只按一次试跑的更新数检查预算，不计未来缓存收益。可以用登记顺序下的完整历史或显式预留给这一台设备估价。两台全部试完的成本和回本历史不适用于单次试跑。默认会等待执行中的试跑完成。启用[中途检查](#试跑中途检查)后，可以在同步边界停止。
- 该模式读取普通登记顺序的历史和缓存，不写部分校准。新回退策略或单次试跑导致的 `budget` 在 SQLite 中记为 `fallback`。成功只保留耗时，不增加历史票数，也不更新首批分片。失败仍会阻止复用。普通缓存若命中已被连续实耗否决的设备也会失效，严格模式仍逐项检查缓存与历史是否一致。

参见 [README 用例](README.md#试跑预算只够一台或为零)与[独立对照及成本核算](benchmarks/LOCAL_FALLBACK.md)。

### 如何判断手动用时区间

在 `AutoDevices` 中使用 `local_fallback="interval"`，或按 [README 的手动记录示例](README.md#用已有手动记录选择设备)执行。适用于单主机、`inline_single=True` 和 `local_single_trials=True`。这项设置只决定需要回退时用哪台设备。若希望禁止新的试跑，同时使用 `probe_budget_seconds=0`。已有历史和缓存继续按正常顺序处理。

**用相同条件下的独立记录。** 同一轮读取历史时，按设备分别保留最多五次单设备手动用时，至少各两次。模型、设备清单、计时窗口、输入周期和预计训练步数都要匹配，记录从开始到结束均在有效期内。计时包含正式任务的模型准备、更新、验证和回调开销，排除选择与外部根费用。试跑、只测过一部分的校准、自动回退和提前接受都不能充当手动对照。

**要求所有对手都满足条件。** 先取手动用时中位数最小的设备。再用它的最慢记录和其他设备的最快记录比较。设 `A` 为优选设备所有合格记录中的最大耗时，`B` 为其余合格设备中最小的单次耗时，`R` 为共同根费用。只有 `B − A > min_gain × (B + R)` 才通过。等号、区间交叠或存在反证时保持原回退顺序。根费用在左右两侧作业相同，只参与计算所需余量。

例如 CPU 耗时为 0.4、0.5 秒，MPS 为 1.8、5 秒。即使取最慢的 CPU 与最快的 MPS 比，仍可节约 1.3 秒。在根费用为零、门槛 5% 时，所需余量是 0.09 秒。原 `auto` 还要求 1.3 秒严格大于双方绝对中位差之和 1.65 秒，会保留原回退。区间方法只收取一次观测波动带来的代价。它保留所有窗口内样本，当优选设备曾异常慢时也可能更保守。这里的区间是实测极值范围，无法保证下一次实际用时。

**连续变慢后撤销偏好。** 从同一份历史中检查该设备最近一次合格手动记录之后的 `fallback`。最近两次同设备、同目标步数的实际回退，如果各自都无法保持相对 `B` 的最低收益，返回 `fallback_slowdown`。一次慢记录不足以触发。下一次独立手动运行会为这台设备重新开始计数，其他设备的记录和其他步数不清除它。若偏好设备本来就是默认设备，撤销偏好也不会自动改选其他设备。过期、失败、时钟回拨与漂移仍按原有规则隔离。

| `plan.local_fallback` 字段 | 如何核对 |
| --- | --- |
| `controls[].min_seconds`、`max_seconds` | 本轮采用的完整观察区间 |
| `candidate_ranks`、`competing_ranks` | 比较的优选设备和最快对手 |
| `saving_seconds`、`required_seconds` | 最小优势和严格门槛 |
| `recent_fallback_seconds` | 优选设备最近至多两次可比回退的正式耗时 |
| `selected_ranks`、`reason` | 最终回退设备和原因。真正启动的设备可能由更高优先级的完整选择决定 |

历史目录缺失或记录不足时没有区间结论。手动使用 `--fixed-device`、预览和实际训练的路径见[复核实验](benchmarks/MANUAL_HISTORY.md)。

### 试跑前还剩多少时间

使用 `local_trial_order="challenge"` 时，可以加 `guard_challenge_target=True`。示例命令行使用 `--guard-challenge-target`。原有行为仍可直接对照。该检查只用于本机两台合格设备中试一台的情形。不会限制训练步数。正式训练的验证和保存成本仍然可能导致实际用时超出目标。

1. 手动选择、断点恢复、仅一个候选、负载检查、历史和缓存按已有顺序处理。若步数不足、试跑预算为零或开始前已耗尽，就保留原判定。
2. 确定回退设备后，给另一台设备计算剩余时间。从用户目标中扣掉启动费、已用选择时间及根节点费用。启动费只在传了 `target_start_time` 时计入。它不扣减 `probe_budget_seconds`。
3. 有剩余时间时，先检查 `local_budget_history` 提供的同设备正式训练用时下限，再加试跑预留。预留取 `probe_cost_seconds`、显式设备预留和有效历史估计中的最大值。没有依据的项目记零。正式训练和试跑是两个阶段，因此费用相加。
4. 若仍有机会达标，再检查独立的试跑预算。未配置试跑秒数上限也可以使用目标预检和 `local_probe_reserves`。试跑结束后按实耗与预测重新判断，预留不重复收取。预算容差不延长用户目标。

| `plan.target.precheck.decision` | 含义 |
| --- | --- |
| `challenge_target_exhausted` | 启动、当前选择与根费用已用完目标时间 |
| `challenge_worker_over_target` | 已有可比记录给出的正式训练用时下限超过余量 |
| `challenge_probe_over_target` | 正式执行下限加上试跑预留超过余量 |
| `run` | 目标检查通过。还要看是否通过独立试跑预算检查 |

预检会保留带符号的 `remaining_seconds`，负值表示目标已经超出。预留和历史下限属于估计，实际执行可能更快。预检直接回退时，`source=budget`、`completed_candidates=0`，`target.checks` 为空。不会写入校准或累积推荐票。若更早的规则直接决定设备，报告里没有 `precheck`。预览与正式运行使用同一规则，实际开始时间可能不同。两者都只按一次任务计算此次试跑成本。

### 试跑中途检查

本机 `local_trial_order="challenge"` 可以搭配 `challenge_cutoff="elapsed"` 或 `"bound"`。使用同一个 `TrainingJob.probe`、`local_single_trials=True`、`inline_single=True` 和正的 `selection_target_seconds`。仅适用两台合格设备各自独跑的场景，不能同时强制完整校准。命令行用法见[完整示例](README.md#试跑已经开始还能省时间吗)。默认 `off` 保留原有流程。试跑前的 `guard_challenge_target` 可独立使用。

检查发生在一次冷步或一个完整的后续计时窗口同步之后。假设计划有一次冷步和六次后续更新，窗口宽度为二，就在完成第 1、3、5 次更新时判断是否继续。完成第 7 次后总是交给完整试跑的目标判断。不会在用户回调中强行取消训练。已用时间包括构造模型、等待、已完成的更新和此前检查。中途检查及发布计时的开销只计入选择耗时，不再加到正式训练的准备时间。

| 先后 | 停止原因 | 判断依据 |
| --- | --- | --- |
| 1 | `seconds_budget_exhausted` | 从选择开始的时间已达到试跑预算 |
| 2 | `challenge_target_exhausted` | 启动、已用选择时间与根费用之和已达到目标 |
| 3 | `challenge_worker_over_target` | 再计入已启用的同设备历史下限后超出目标 |
| 4 | `challenge_projection_over_target` | 仅 `bound` 检查。即便余下窗口用时为零，最小训练预测加上已花时间与根费用仍超过目标 |

计算下限时，每个已测窗口按窗口内每步均值展开，未测部分按零秒填入。固定长度使用一次冷步与其余样本的中位数。周期输入分别按每类首步、后续中位数和出现次数计算。只计划采一次的类别仅计该步。省略未来准备时间和不确定性，历史下限和训练预测取较大值。**这是评分公式的下限，实际训练可能更快也可能更慢。** 窗口内的单步、清理和最后的验证都可能导致超时。

在 `plan.probe_cutoff` 查看 `planned_steps`、`completed_steps`、`window_seconds` 和 `checks`。每次检查给出 `elapsed_seconds`、`training_floor_seconds`、`estimated_min_seconds` 和判断。试跑准入和实际派发分别记在 `elapsed_before_seconds` 和 `trial_started_seconds`，都以选择开始为零点。只完成一部分的记录放在 `plan.partial_probe`，不增加完整候选数，不触发提前接受，不写校准或推荐票。正式作业重新构建模型，仍可按原规则复核当前负载。预览没有实际试跑，因此不会产生中途判断。详见[实验和离线复核](benchmarks/PROBE_CUTOFF.md)。

### 周期变长的训练与恢复

在 [Transformer 示例](examples/train_transformer.py) 中，`--sequence-cycle` 同时控制真实批次和 `AutoDevices.step_cycle`。复制任务长度为 2 至 16，GPT-2 长度为 2 至 128。用逗号分隔。直接使用 Python API 时，必须在批次函数中按全局步数取对应长度。只指定 `step_cycle` 不会重写应用的输入。

周期中各类长度按实际出现的次数投影。参考[变长训练示例](README.md#按周期改变输入长度)，两种长度和 `--probe-repeats 5` 会提供一次冷步加五次更新，每种长度各抽三次。若长度类别多于试跑更新数，会保留原有的覆盖不足回退。周期和分组计时窗口 `probe_window_steps > 1` 互斥。应用的样本分布或数据位置发生变化时也请更新训练标识。

历史和断点标识包含整个有序周期。即使只改变还没执行到的长度，也不能复用原断点。验证集保留原生长度 6、GPT-2 长度 128。选择记录、逐步有效 token 以及恢复后的模型与优化器摘要可按[实测说明](benchmarks/CHALLENGE_BUDGET.md)复核。

### 让手动运行成为正式历史

dev38 中，单机上的 `--cluster --fixed-device cpu` 与相同条件的自动选择可以共享正式训练历史。固定路径仍只执行指定设备。过期、负载、同长度、失败与漂移限制继续生效。自定义探针、没有绑定标准任务的固定设备、恢复调用和物理多机不会通过这条新规则合并。旧版按设备隔离的记录不会迁移。

自动选择至少需要两个组各有三次独立、完整、同长度的有效运行，并通过收益与波动检查。选中 `history` 的后续任务不会给自身增加独立票数。即便试跑预算为零，也可以复用已经积累的历史。请优先使用本来需要运行的实验，额外收集六份记录往往不划算。详见[实测协议与费用核算](benchmarks/LOCAL_TRIALS.md)。

dev39 对历史再加两项检查。

- 如果已配置的 SQLite 历史文件存在却读不出，`history_unavailable` 会阻止本次依赖旧缓存或旧校准。尚未建库的空目录仍可使用有效缓存。历史恢复可读后重新判断。
- 同等训练步数下，若按历史推荐的某组两次实耗都慢于另一组至少三条独立对照的中位数，且两次都超过收益门槛和计时波动余量，报告 `contrary_training_times`。比较包含额外根节点费用。旧计时、校准与推荐暂时失效，不直接改选另一组。当前步数的一轮完整重测或两组重新积累的充分独立对照可以解除本次否决。有效期和最近 256 条记录共同限定回看范围，过期或移出窗口的证据不会永久生效。

提前接受的 `target` 任务可保留实耗用于诊断。成功记录可在显式启用 `local_budget_history` 后限制提前接受，不参与投票、估算漂移、首批分片或完整校准复用，失败仍能阻止使用旧依据。

## 按训练预算选择设备

`cluster.launch` 默认仍使用全部设备。要让 TinyDecoder 自动选择参与设备，可设置 `benchmark.device_policy` 为 `auto`，或使用下列命令。每次运行使用新的输出路径。

```sh
python benchmarks/hybrid_decoder_scaling.py --mode cluster --steps 128 --batch 64 \
  --device-policy auto --selection-cache .training/device-selection --output .training/auto-128.json
```

候选包括各单设备、每台主机的加速器组和全设备组，以及跨主机的加速器组和全设备组。此示例由节点 0 读取数据和写报告，因此只考虑能由节点 0 担任 rank 0 的组合。独立进程使用临时模型、优化器和数据试跑。按启动与退出开销、首步耗时、后续步耗时中位数和预计步数估计总成本。组合相对最快可用单设备的预期节省须同时超过 5% 和测量波动余量。

报告的 `device_selection` 包含原始设备表、选中 rank、候选计时、选择原因和本次决策耗时。冷启动先判断是否值得试跑。没有秒数估计时，用试跑更新数与所有预计作业的总步数比较。超过默认 25% 上限或达到最低预期收益比例（默认 5%）时跳过试跑，优先选可行的首个加速器。这个启发式选择记录为 `source=budget`。估计收益比率不能直接解释为实际节省时间。

| 参数 | 用途 |
| --- | --- |
| `--expected-steps 48` 或 `--prior-quality REPORT` | TinyDecoder 的提前停止任务可估计运行长度，不修改训练上限。见[按验证历史估计](#训练可能提前结束时) |
| `--expected-runs 5` | 预计同配置共执行五次，包含本次。没有计时缓存目录或要求多次校准一致时按一次计算，避免重复支付校准费 |
| `--probe-cost-seconds 6 --saving-per-run-seconds 2` | 提供整轮试跑预计花费和每次训练可能节省的时间。若可复用次数乘以预计节省不足以覆盖成本，就跳过试跑。示例数值需按任务估计 |
| `--probe-budget-seconds 0` | 禁止新试跑，仍可读有效缓存。正值在每组试跑前检查，正在执行的一组可能超时，超出秒数写入报告 |
| `--guard-probe-budget` | 与 `--probe-budget-seconds` 同用。用本次最快的实测耗时估算其余候选的成本。有本地历史时，还会在第一次试跑前检查预算是否够用 |
| `--preview-devices` | 单机预览选择和预算。不会自动执行计划 |
| `--probe-payback robust` | 用近期完整校准的获选次数、波动和同长度实耗修正试跑收益。需要 `--history-dir` |
| `--probe-payback observed` | 用正式训练记录限制从短任务推算的试跑收益。需要 `--history-dir`，详见[跨步数预测](#短校准能支持多长的预测) |
| `--probe-payback eligible` | 只把经过正式评分能获选的组合计入预计收益。需要 `--history-dir` |
| `--probe-payback median` | 用已有完整校准的中位数判断是否试跑。需要 `--history-dir`，默认 `optimistic` |
| `--probe-forecast-tolerance-seconds` | 预测略超预算时允许继续比较，默认 0。正值需要开启秒数保护，且不得大于预算。实际用时达到预算时仍停止派发 |
| `--calibrate` | 缓存未命中时允许跳过按步数的限制，仍尊重秒数预算 |
| `--accelerator-primary` | 只比较加速器担任主进程的候选。CPU 仍可参与联合训练。默认关闭 |
| `--probe-repeats 15` | 每个候选在首步后再更新 15 步，实际计费共 16 步 |
| `--probe-window-steps 3` | 每连续 3 次更新记录一次外层同步时间。条件见[计时段设置](#保留加速器并调整试跑长度) |
| `--trace-probe-steps DIR` | 仅 TinyDecoder 单机自动选择。用新的私有目录记录各候选的实际步骤、分配和主进程耗时 |
| `--max-candidates 4` | 限制组合数，保留全部符合条件的单设备，额外考虑只增加一台辅助机 |
| `--selection-cache DIR` | 默认保留原始试跑计时一小时，每次按新步数重新估计 |
| `--max-age-seconds 900` | 仅用最近 900 秒内的有效计时。默认 3600 秒。配合历史目录或计时缓存目录使用 |
| `--history-dir DIR` | 在协调机自愿保存最近 256 次作业的本地统计，不保存样本、权重或异常正文。多次独立实耗可用于比较，失败或持续偏差会使历史判断失效 |
| `--reuse-calibrations` | 配合 `--history-dir` 按新步数重算最近 2 至 5 轮独立完整校准。默认关闭。与零秒预算同用时无需新增试跑 |
| `--require-calibration-agreement` | 即使原始缓存命中，也要按当前预算核对多份校准。需要 `--history-dir`。适合已有多次正常训练记录、担心单次计时波动的任务 |
| `--reuse-first-batch` | 实验选项，必须配合历史目录。只允许已有独立对照的双参与者动态任务尝试调整第一批，默认关闭 |
| `--target-loss 2.75 --validate-every 16` | 每 16 步和步数上限用固定 CPU 验证集检查一次，达到阈值后同步停止。适用于本页 TinyDecoder 基准 |
| `--fixed-ranks 0 1` | 按原始 rank 显式指定候选组，配合历史目录收集手动对照，不能与 `--calibrate` 同用 |
| `--link-profile NAME` | 网络或负载环境变化时更换标识，隔离计时与历史 |
| `--check-cpu-load` | 使用可选的 `load` 依赖。样本显示繁忙、变化较大或无法取得可靠读数时，跳过自动试跑和旧的设备推荐。保留手动选择和显式校准 |
| `--check-links` | 多机作业在选择前测量 Store 空载和两个方向各 64 KiB 载荷的往返中位数。任一指标变化至少两倍且相差至少 1 毫秒时隔离旧记录。包含主机调度和 Store 开销，无法直接换算为物理带宽 |

程序接口还允许用 `probe_cost_seconds` 和 `saving_per_run_seconds` 提供已有估计，用 `root_costs_seconds` 指定各物理节点作为根时额外的数据迁移等开销。只填写试跑与正式工作进程均未计入的成本。

使用 `AutoDevices(..., history_dir=目录, fixed_ranks=(0, 1))` 可指定候选清单中的一组原始 rank，积累可比的正式作业计时。去掉 `fixed_ranks` 后，至少两个候选各有三次独立实耗且其中包含单设备时，才可能按历史推荐。历史推荐产生的结果不重复用作选优证据。链路观察和历史记录均需显式开启。

只开 `--history-dir` 时，跨步数的校准记录可让系统跳过预计不划算的试跑。检查 `device_selection.plan.cost_source` 和 `cost_prior` 了解依据。开启 `--reuse-calibrations` 或传入 `AutoDevices(..., history_dir=目录, reuse_calibrations=True)` 后，这些记录还能直接用于选设备。

| 按优先级检查 | 报告里的 `source` |
| --- | --- |
| 明确指定的组合，或只有一台可用设备 | `manual`、`only_device` |
| 开启 CPU 检查，任意主机没有确认轻载，且未要求显式校准 | `load` |
| 按预计步数或默认上限匹配到足够的独立实耗，且通过收益和波动检查 | `history` |
| 命中有效原始缓存，且没有要求多次校准一致，用预计步数或默认上限重新评分 | `cache` |
| 开启校准复用，多次校准对新步数给出一致、有足够余量的建议 | `profiles` |
| 其余情况根据预算试跑或直接选可行设备 | `measured`、`budget` |

显式试跑费估计和 `--calibrate` 会跳过多次校准复用，仍尊重优先级更高的选择和秒数预算。零秒预算只禁止新试跑。查看 `plan.profile_reuse.reason` 判断是否采纳已有计时，`plan.skip_reason` 解释试跑预算或采样覆盖情况。多次校准结论冲突、波动过大或与现有同预算实耗相反时会放弃复用。复用产生的结果不会成为新的独立校准。如果最近两次都明显慢于同预算的独立实耗，后续会暂停用历史推选该组合。具体计算和样本限制见[校准复用实测](benchmarks/PROFILE_VALIDATION.md)。

## 正式训练解释

需要知道**这次实际选了什么、预计多快、跑完偏差多少**时，给正式作业加 `--explain-selection`。要在训练前只读检查，另用 `--preview-devices`。两者互斥。原生 Transformer 的示例见 [README](README.md#查看正式训练的选择和实耗)。TinyDecoder 请加 `--mode cluster --device-policy auto`，输出在 `device_selection.explanation`。没有缓存和历史目录也可以使用。

Python 调用时，给各节点传入一致的 `AutoDevices(..., explain_selection=True)`。从节点 0 的 `membership = launch(...)` 返回值读取 `membership.selection["explanation"]`。回调中只能看到选择时已有的预测。需要训练结束的实耗时，请等待启动器返回。

| 字段 | 用法 |
| --- | --- |
| `source`、`reason`、`selected_ranks` | 查看实际决策来源、原因和入选设备在原始列表中的编号 |
| `reuse_reason`、`prior_count`、`prior_winners`、`prior_candidates` | 核对本轮决策可见的独立校准及它们按目标步数重新评分的结果。未采纳的计时也可能显示在这里，数目不代表历史库的总记录数 |
| `candidates`、`projected_steps` | 正式采用的候选预测及其适用步数。手动指定或预算回退没有预测，列表为空 |
| `selection_seconds` | 选择器记录的耗时，包含已执行的试跑。跳过选择的单设备快速路径记为零 |
| `vs_fallback` | 与跳过试跑时默认选用的组合比较。`projected_saving_seconds` 是预计每轮节省，`after_selection_seconds` 再扣除本次选择总耗时。`minimum_runs` 假设后续免费复用、每轮收益不变、直接启动的选择成本为零，取严格回本所需的最少总次数。缺少可比预测时整段为空，预计无正收益时次数为空 |
| `actual` | `elapsed_seconds` 从选择后分派到所有参与主机完成，包含工作进程初始化、更新、验证与等待。`training_seconds` 为训练循环，`other_seconds` 为其余费用。两者都没有覆盖命令的完整启动和退出 |
| `comparison_status`、`error` | `components` 可对比总耗时和分项，`total_only` 只能核对总耗时。`different_steps`、`unknown_steps`、`no_forecast` 不计算误差。误差为实际减预测，正值表示实际更慢。按多份校准分别取中位数时，将 `aggregation_seconds` 加到两项误差之和上可还原总误差 |

`TrainingJob.run` 自动在 rank 0 同步设备并计时，计入更新、调度器和检查点提交，排除最终验证。已有 `timing_window_steps` 时复用窗口总和。默认关闭，不改变试跑次数、样本顺序或缓存格式。同步本身可能产生开销。

自定义 worker 可以在 rank 0 的正式作业中调用一次 `ctx.report_training_time(seconds, steps=completed)`。用本地单调时钟测量同步后的时间，只传这次实际执行的步数。内置训练器的计数优先。不要在试跑或已使用 `TrainingJob.run` 时重复上报。TinyDecoder 中途验证可能提前停止，这条路径不提供循环分解。重启时已完成的步骤与本次更新分开统计。

**多台候选主机。** dev35 起，`source=history` 和试跑评分都计入根节点的外部费用。历史路径保留 `median_seconds` 的原值。配置非零费用时，`explanation.candidates` 给出每项 `root_cost_seconds` 和含费用的 `projected_seconds`。计算工作进程误差与判断速度变化时会扣除外部费用。主机间有多张卡时也只收一次根节点费用。详见[三组迁移费用对照](benchmarks/ROOT_COSTS.md)和[单机计时分解](benchmarks/EXPLAINED_SELECTION.md)。

## 直接复用与有效期

有一台加速器和 CPU 时，下面的原生 Transformer 示例可以从空目录演示两次校准、投票、过期和预览。用新的目录执行。本来就有同类记录时，可跳过额外采集。不要为一次短任务专门收集两份历史。

```sh
for run in 1 2; do
  python -B examples/train_transformer.py --cluster --steps 48 --accelerator-primary \
    --probe-repeats 3 --history-dir .training/direct-history --calibrate
done
python -B examples/train_transformer.py --cluster --steps 48 --accelerator-primary \
  --probe-repeats 3 --history-dir .training/direct-history --reuse-calibrations \
  --probe-budget-seconds 0 --preview-devices
```

两次采集使用相同示例和输入，每次都会运行正式训练。无须传入缓存目录。最后一条去掉 `--preview-devices` 后运行正式作业。把 `--max-age-seconds 0.001` 加到预览命令，可以检查超过一毫秒的记录如何失效。此项只限制读取，不删除已有文件。Python 入口使用 `AutoDevices(..., max_age_seconds=900)`。TinyDecoder 的缓存参数为 `--selection-cache`，原生示例用 `--cache-dir`。

| 看到的结果 | 含义 |
| --- | --- |
| `source=profiles` 且 `plan.profile_reuse.reason=accepted` | 直接采用近期独立校准，正式作业不会成为新的一票 |
| `profile_disagreement` | 按目标步数重算后有不同赢家。零预算无法发起新测量 |
| `projection_drift` | 多次校准的赢家一致，但获选设备或单设备基线的预计用时极差超过中位数的 15% |
| `insufficient_profiles` | 合格独立校准少于两次。检查有效期、工作负载、版本、试跑长度和候选限制 |
| `history_unavailable` | 当前进程无法读取历史。检查 SQLite 支持和目录访问权限。零预算时不试跑，恢复读取后可再次使用仍然有效的记录 |
| `source=cache` | 命中原始计时缓存，优先级高于普通校准复用。需要多份记录同意时，可使用 `--require-calibration-agreement` |
| `source=load` | 启用负载检查后，忙碌或无法确认空闲时跳过自动复用。显式手动选择保持有效 |

即使预算为零，预览也会展示参与投票的两至五份计时。失败或持续偏差导致失效时，旧计时不参与评分。启动时重新读取历史，预览与启动之间新提交的记录可能改变决定。`--reuse-calibrations` 与 `--probe-payback robust` 的作用不同。前者尝试直接选择，后者在仍需要试跑时估算回本机会。二者的效果分别见[复用对照](benchmarks/DIRECT_REUSE.md)和[试跑成本](benchmarks/ROBUST_PROBE.md)。

## 训练期间 CPU 变忙时

[16 次实测](benchmarks/TRAINING_SHIFT.md)用两个新种子反向交错，四组都在第 576 步达标。每组分别测固定 M5、固定联合、自动零预算和现场校准。按整项耗时与同组更快的固定方案相比，零预算的差距中位数为 +2.09%，最差 +10.55%。现场校准为 +11.32% 和 +15.04%。三次选中联合，训练循环省下的时间都少于当次额外的选择耗时。另一次在正式训练开始前，联合试跑本身已经偏慢。

单次任务建议先用 `--probe-budget-seconds 0` 留下对照。有多轮同类工作时，再核对试跑成本能否摊回。若开头表现正常但中途减速，用[分段计时](README.md#定位训练中途变慢的阶段)核对 CPU 样本数和每段用时。单靠分片变化无法确认外部竞争。本版保持原有默认选择和手动路径，运行中不会自动改变拓扑。

## 训练可能提前结束时

[23 次长短任务实测](benchmarks/EXPECTED_STEPS.md)中，3 个种子提供历史报告，另外 4 个种子分别比较五种方案。所有任务都达到验证目标。下表是两种自动方案相对同轮更快的固定方案多用的时间，包含校准和启动。

| 任务 | 按步数上限的中位数 | 最差 | 按历史估计的中位数 | 最差 |
| --- | ---: | ---: | ---: | ---: |
| 第 48 步达标，上限 512 | +91.95% | +93.30% | +2.03% | +2.26% |
| 第 1,280 步达标，上限 1,792 | +0.31% | +1.82% | +7.82% | +22.53% |

短任务两次都跳过了试跑。长任务两次都保留试跑，与零预算相比分别多花 19.12 秒、节省 5.10 秒。两种长度各只有两个对照种子，长任务收益仍不稳定。若专门运行先验任务，短任务的两份报告合计另需 9.53 秒，长任务的一份需 94.30 秒。优先使用已有报告。计时来自 dev28 候选包，最终脚本加强了报告核对，具体差异见实测说明。

如果设定了 512 步上限，预计约 48 步达到验证目标，可在选择器中传入 `AutoDevices(job.probe, steps=512, expected_steps=48, workload=...)`。这个估计只影响试跑预算、已有计时的比较和设备评分。`TrainingJob.run` 仍执行自己配置的步数。要在验证达标时提前结束，需要训练循环实施停止条件，例如下方的 TinyDecoder 示例。所有主机使用相同估计。显式的 `saving_per_run_seconds` 请按预计长度填写。

TinyDecoder 支持传入 `--expected-steps`，也可以用 `--prior-quality` 读取先前任务的原始 JSON 报告，两种方式二选一。下面在有 MPS 的 Mac 上运行，用两个种子分别训练。已有合格旧报告时直接从第二个种子开始。第一次使用会下载固定语料，已有文件会先核对摘要。每次使用新的输出目录。

```sh
python -B benchmarks/train.py prepare --data .training/tiny-shakespeare.txt
mkdir .training/early-run
for seed in 54901 54911; do
  python -B benchmarks/hybrid_decoder_scaling.py --make-fixture --batch 64 --steps 512 \
    --seed "$seed" --fixture ".training/early-run/$seed.pt"
done
python -B benchmarks/hybrid_decoder_scaling.py --mode native --devices mps --microbatches 16 \
  --batch 64 --steps 512 --seed 54901 --fixture .training/early-run/54901.pt \
  --target-loss 2.75 --validate-every 16 --output .training/early-run/previous.json
python -B benchmarks/hybrid_decoder_scaling.py --mode cluster --device-policy auto --accelerator-primary \
  --batch 64 --steps 512 --seed 54911 --fixture .training/early-run/54911.pt \
  --target-loss 2.75 --validate-every 16 --prior-quality .training/early-run/previous.json \
  --output .training/early-run/current.json
```

- `--prior-quality` 可重复。输入仅限本机固定长度、预先制备的 TinyDecoder 任务。旧报告要与当前模型、代码、优化器、批量、验证数据、目标与检查间隔一致，种子、训练输入和初始权重必须独立。脚本会检查记录是否完整，不会读取当前任务的验证结果或把旧种子的设备计时移到本次缓存。请只使用可信的本地文件。
- 旧任务未达标，或只在没有落在正常验证周期的末步达标时，保守计为本次上限。其余按首次达标步数与本次上限的较小值计。排序后选中间值，偶数份取中间两个中的较大值。单份证据标为 `single_seed=true`。若没有可比报告，可省略该选项，默认按上限判断。
- 检查 `current.json` 中的 `quality_prior.expected_steps`、`device_selection.plan.skip_reason` 和 `quality_target.first_hit_step`。估计有误时训练仍可继续到上限。使用 `expected_steps` 的自定义回调若没有通过 `ctx.trainer()` 记录步数，会跳过成功耗时写入。部分训练也不会记为完整的上限任务。
- [长短任务实测与复现](benchmarks/EXPECTED_STEPS.md)按新种子对照两种固定组合、零预算、按上限试跑和历史估计。用 `python -B -S benchmarks/check_expected_steps.py` 可离线复核。

## 用历史判断试跑能否省时

**训练有提前停止条件时，先用空缓存和零预算。** [三条校准和负载变化的 57 次实测](benchmarks/HISTORY_SHIFT.md)中，512 步的任务全部在第 48 步达标。同一个提前停止任务在空闲、CPU 竞争和撤去竞争三个阶段各跑两轮。6 轮最快的固定对照都是单 M5。相对该对照，零预算的整项耗时差距中位数为 0.45%，最差 2.45%。已有三条独立校准时，默认规则六次都启动了无收益的试跑，中位数规则六次都跳过。两种规则的整项耗时差距中位数分别为 90.74% 和 1.47%。中位数规则与零预算的差距接近重复计时波动。样本只用一个种子，尚未验证有收益的试跑能否被保留。未提供预计步数时，仍按步数上限判断。若目录中已有计时，零预算仍可能命中缓存。

对只跑一次的任务，先用 `--probe-budget-seconds 0` 和空缓存作对照。已有同类任务的校准记录、又需要判断是否值得重新测量时，可以给原生 Transformer 示例或 TinyDecoder 加 `--probe-payback median`。设置 `--history-dir`，协调机就能读取本地记录。

下面用有 MPS 和 CPU 的机器演示。先用新目录采集一条 8 步记录，第二次故意不指定缓存目录，让选择器根据历史判断 256 步任务是否值得试跑。日常使用可以直接保留正常训练积累的记录，专门采集要额外花时间。

```sh
python -B examples/train_transformer.py --cluster --steps 8 --accelerator-primary \
  --probe-repeats 5 --calibrate --guard-probe-budget --probe-budget-seconds 60 \
  --history-dir .training/payback-history --cache-dir .training/payback-cache
python -B examples/train_transformer.py --cluster --steps 256 --accelerator-primary \
  --probe-repeats 5 --probe-payback median --guard-probe-budget --probe-budget-seconds 60 \
  --history-dir .training/payback-history
```

在自己的脚本中可传 `AutoDevices(..., history_dir=path, probe_payback="median")`。下表中的五种模式都在试跑前做判断。

| 模式 | 如何估算一次完整校准的成本 | 如何估算一次训练可能节省的时间 |
| --- | --- | --- |
| `optimistic`，默认 | 至少两条完整记录，采用偏低的估计 | 比较各候选相对直接启动方案的耗时差，计入测量波动带来的潜在收益 |
| `median`，可选 | 最近最多五条合格记录的耗时中位数，一条也可用 | 在每次校准内先算同一个候选与直接启动方案的时间差，再按候选分别取中位数。取其中最大的预计节省，最低为零 |
| `eligible`，可选 | 与 `median` 相同 | 每次先按正式评分筛选，落选记零，再对固定组合取中位数 |
| `robust`，可选 | 中位数加绝对偏差中位数，上限为已测最大值 | 要求至少两次完整计时且获选过半，再从 `eligible` 收益中扣除波动和不利的预测偏差 |
| `observed`，可选 | 与 `robust` 相同 | 只给有效历史覆盖的训练步数计算收益。两边都积累足够的其他步数下的正式计时后，允许跨步数外推并计入循环误差 |

预计节省乘以可复用的运行次数不超过成本时，报告会给出 `estimated_cost_exceeds_savings`。`cost_source` 为 `history` 时，`cost_prior.runs` 是实际采用的记录数，`probe_cost_seconds` 和 `saving_per_run_seconds` 分别是本轮成本与单次预计节省。TinyDecoder 将这些字段放在 `device_selection.plan`。单条历史只能阻止试跑，不能据此指定参与设备。五种模式都保留原有的步数门槛、秒数预算、手动选择和负载保护。显式成本估计优先，`--calibrate` 可主动跳过收益比较。

若命中可用计时缓存，选择器可直接重算设备得分。切换判断模式本身不改变缓存标识。若首步加后续试跑更新共需 6 步，而实际任务仅有 2 步，试跑将重复前两批。新版本只允许同样长度的任务使用这份原始缓存。已完整覆盖 6 步的计时仍可用于更长任务。历史中的失败与持续预测偏差继续参与检查。

在 M5 与 CPU 的四组 TinyDecoder 对照中，只有一条历史时，中位数规则四次都跳过了试跑。两组 384 步任务分别省了 5.05 秒和 6.09 秒。以验证损失 2.15 为目标时，一组多用 1.05 秒，另一组省了 1.54 秒。

已有两条历史时，两组达标任务相对最快固定方案的整项耗时差距中位数从 9.08% 降到 1.31%，最差从 12.87% 降到 4.66%。同两组零预算的中位差为 1.34%。不建议为一次训练专门收集两份校准。样本有限，默认规则保持不变。

见[50 次训练和同质量对照](benchmarks/PROBE_PAYBACK.md)。

## 短校准能支持多长的预测

`observed` 是可选的试跑预算策略。它只能收紧 `robust` 给出的收益。能否直接用旧校准、按什么标准选设备、如何分批和更新模型都沿用原有逻辑。若已有合格缓存、历史推荐或明确指定的设备，可能根本不需要定价。

**怎样读结果。** 在预览的 `estimate.observed_savings` 或正式选择的 `plan.cost_prior.observed_savings` 中，每行对应一个固定设备组合。先在 `robust_savings` 的同一行查看获选次数与波动。再看 `candidate_loop` 与 `fallback_loop`。前者对应候选，后者对应不试跑时优先使用的单设备。两边各自的 `runs` 只计与目标步数不同、实际完成过该侧训练的记录。两侧各有至少两次时，`paired_support` 才为真。这里的两侧计时来自不同作业。

1. 在最近至多五次合格校准中，先按目标步数重算。每份只给获选的一组记收益，落选为零。若两侧记录不足，未验证的额外步数不增加收益。每份以目标和该次历史步数中较短的一方计算，计入启动和外部费用，且上限为原目标收益。取中位数得到 `capped_seconds`。两侧记录充足时沿用原目标收益中位数。
2. 对来源步数为 `n` 的一次正式循环，将实测用时减去冷步和 `n - 1` 个中位热步的预测用时，再乘 `(目标步数 - 1) / (n - 1)`。每侧的中位偏差记在 `median_error_seconds`。只有该侧至少两次有效时才扣费。候选比预计慢、回退设备比预计快都会降低收益。反方向不额外加分。这个估计假定误差随热步数变化，冷启动波动仍可能扭曲它。
3. 每一侧分别取同长度整项误差和上述跨长度循环误差中较大的不利扣费，避免重复扣除。再扣除 `robust` 原有的收益波动。最终 `saving_seconds` 不超过 `robust`。没有过半获选等否决仍然有效。`limited_horizon` 或 `loop_error` 表示限制来自步数覆盖或循环误差。是否付费还取决于成本、预算和实际可复用次数。

**采集与失效。** 同时设置 `history_dir` 和 `explain_selection=True`。命令行对应 `--history-dir` 与 `--explain-selection`。使用支持计时的训练入口，或按[正式训练解释](#正式训练解释)报告训练循环与步数。完整试跑后的正式训练成功且步数一致时，本机 SQLite 才会在相应行附加一个秒数 `training`。缓存命中、复用、手动选择、失败、应用首批分配建议或有效计时缺失的记录都不会补作独立循环。历史过期、失败和持续偏差沿用现有失效规则。旧数据库在第一次保存合格的循环时间时才加列。只读预览不迁移数据库。

**边界。** 同长度记录参与原来的误差检查。已有校准但没有正式循环计时，仍可按历史任务长度限制外推。完全没有可用历史时，步数和秒数预算仍可能允许试跑。必须禁止付费时设 `--probe-budget-seconds 0`。配置 `step_cycle` 的周期任务沿用 `robust`，历史定价时报告 `observed_fallback=step_cycle`。训练中改变工作负载或无规律变长时，单一热步估计也可能失准。

在[本轮小型 Transformer 对照](benchmarks/OBSERVED_PAYBACK.md)中，跳过重新测量后使用 M5，错过了 CPU 更快的机会。已有可信历史时可先试[直接复用](#直接复用与有效期)。不建议为了单次训练额外跑两份校准。

## 保留加速器并调整试跑长度

只想比较“加速器独跑”和“CPU 帮忙”时，可以加 `--accelerator-primary`。在只有一块 M5 和 CPU 的机器上，选择器会比较 M5 和 M5＋CPU，省去单 CPU 的试跑。这个限制会排除 CPU 独跑最快的情况。若数据所在的根节点只有 CPU，请保留默认设置。

下面用随源码提供的 Transformer 示例校准一次，第二条命令在新步数下复用。首次使用新的缓存和历史目录，两条命令在同一环境和目录中依次运行。第二次禁止试跑，未命中缓存时使用符合条件的单设备。

```sh
python -B examples/train_transformer.py --cluster --steps 64 --accelerator-primary \
  --probe-repeats 15 --probe-window-steps 3 --calibrate --probe-budget-seconds 60 \
  --guard-probe-budget --cache-dir .training/window-cache --history-dir .training/window-history
python -B examples/train_transformer.py --cluster --steps 128 --accelerator-primary \
  --probe-repeats 15 --probe-window-steps 3 --probe-budget-seconds 0 \
  --guard-probe-budget --cache-dir .training/window-cache --history-dir .training/window-history
```

在自己的脚本中，对应参数是 `AutoDevices(..., accelerator_primary=True, repeats=15, probe_window_steps=3)`。三个参数可以独立设置。

- `accelerator_primary` 默认关闭。开启后只保留首个进程使用加速器的候选，CPU 可以作为辅助设备。没有符合条件的加速器会报错。手动指定 `fixed_ranks` 或 `fixed_devices` 时请去掉该限制。
- `repeats` 是首步之后实际更新的次数，范围为 3 至 100。原生 Transformer 示例默认 3，TinyDecoder 默认 5。设为 15 时，每个候选执行 16 次真实更新。上述两组候选共用 32 次更新做校准，正式训练仍从原始权重和第一个批次开始。
- `probe_window_steps` 默认为 1。设为 3 时，首步单独计时，后面连续执行 3 步再做一次外层同步。每段按最慢进程的总时间除以 3，按原有步骤数展开后用于估算。15 个更新得到 5 个连续计时段。训练器内部需要的逐步同步仍会执行。这个参数必须整除 `repeats` 且至少留下 3 个完整计时段。周期变长任务仍逐步计时。

更改候选限制、试跑步数或计时段长度都会隔离旧计时。为核对 TinyDecoder 的逐步分配，可以给单机自动选择命令添加 `--trace-probe-steps 新目录`。开启记录也会隔离计时，目录名本身不影响复用。

在 M5 与 CPU 的两组 64 步和两组 768 步 TinyDecoder 对照中，16 次含现场校准的训练总耗时均超过同组零预算训练。在两组长任务中，零预算相对最快固定方案的耗时差距中位数为 1.33%，最差为 2.88%。复用每 3 步计时的短任务缓存时，第一组比零预算快 1.34 秒，第二组慢 5.95 秒。建议先用零预算作对照，再根据同类任务的实际耗时决定是否校准。每种长度只测了两个种子，无法推断其他机器和模型的收益。

若要复现零预算对照，使用空缓存和空历史目录，并传入 `--probe-budget-seconds 0`。上面的第二条命令保留了第一次的缓存，演示的是复用。

见[46 次交错实测和逐步计时](benchmarks/PROBE_WINDOWS.md)。

## 多次启动时减少导入耗时

**单次短任务可以先把试跑预算设为零。** 反复启动训练进程，且新环境还没有依赖的字节码时，可用已安装 `forest-p[torch]` 的解释器准备一次。在解压后的源码目录选择一个新的私有目录。下例适用于 macOS 和 Linux，后续只需执行训练命令。

```sh
python -B -m forest_p_prepare --output "$PWD/.training/imports-1"
PYTHONPYCACHEPREFIX="$PWD/.training/imports-1" python -B examples/train_transformer.py \
  --cluster --steps 64 --probe-budget-seconds 0
```

只装 wheel 就能运行准备命令，也可用 `forest-p-prepare-imports --output "$PWD/.training/imports-1"`。两个入口都只在子进程导入 PyTorch 和训练模块，并用一个 CPU 张量创建 AdamW。不会启动训练。输出的 `seconds` 只计算准备函数本身，实际成本还包括进程启动、导入和退出。

字节码可执行，请只使用自己的目录。`-B` 禁止写入，允许读取现有文件。更换解释器或依赖、上次准备失败时，请换一个新目录。切换 `PYTHONPYCACHEPREFIX` 也会隔离设备缓存和实验历史。

在一台 M5 的全新安装环境中，每个入口各计时两次。轻量模块整条命令的中位数为 3.47 秒，命令行入口为 3.62 秒。原入口 `python -B -m forest_p.prepare_imports` 仍可用，父进程会先初始化包，这次中位数为 7.91 秒。六次各生成 1,923 个文件，共 49,813,016 字节。[上版的准备前后对照](benchmarks/PROBE_BOUNDARY.md)显示，若只跑一次零预算短任务，准备成本可能超过收益。已有字节码的环境需要单独测量。

## 长任务是否值得试跑

dev24 在同一台 M5 上，两组 1024 步 TinyDecoder 现场校准都选了 M5 与 CPU 联合。相比零预算自动模式，训练阶段分别节省 5.56、8.14 秒。计入选择、启动和退出后，第一组多用 1.39 秒，第二组节省 0.90 秒。用两份 64 步校准缓存重算长任务时都选了单 M5，分别比零预算多用 1.28、3.10 秒。缓存和零预算使用相同设备，单次计时差包含运行波动。仅有两组，不能据此认定某个步数一定能收回校准费。

**两组长任务都由固定联合最快。** 相比各组最快固定方案，现场选择多用时间的中位数为 6.26%，最差为 6.78%。零预算的相应差距为 5.94% 和 8.06%，复用短任务缓存为 9.02% 和 12.46%。三个方案都未达到路线图中差距中位数不超过 5% 的目标。有同环境、同长度的可靠对照时，可直接指定已验证的方案。

TinyDecoder 单机基准可在 `--mode native` 或 `--mode cluster` 下同时启用 `--trace-phases --trace-startup`，仅支持训练结束时统一验证。主报告保存训练进程的时间点，旁边的 `*.startup.json` 记录父进程的时间点。测量从启动到退出的总耗时仍需在命令外计时。详见[28 次实测、逐步计时及复现方法](benchmarks/LAUNCH_COST.md)。

```sh
python -B benchmarks/hybrid_decoder_scaling.py --mode cluster --device-policy auto \
  --probe-budget-seconds 0 --workload tiny --batch 64 --steps 64 --cpu-threads 4 \
  --data .training/tiny-shakespeare.txt --trace-phases --trace-startup \
  --output .training/launch-example.json
```

## 序列长度按周期变化时怎么选设备

如果前七步都是短序列，连续测六步就会漏掉后面的长序列。已知重复规律时，可以把每一步的序列长度作为类别传给 `AutoDevices`。下面假设已有一个 `TrainingJob`，它的 `batch` 按全局步号生成对应长度的数据。

```python
from forest_p.cluster import AutoDevices

policy = AutoDevices(
    probe=job.probe, steps=job.steps, workload="my-decoder-v1",
    repeats=5, step_cycle=(16,) * 7 + (128,) * 7,
)
```

- `step_cycle` 是一个周期的正整数元组，只描述试跑成本的类别。省略时仍从开头连续试跑。正式训练沿用原有数据、优化器和步序。
- 以 112 步为例，试跑读取第 0、1、2、7、8、9 步，两种长度各取三次，各按实际 56 步估算。检查 `device_selection.plan.step_cycle` 和候选里的 `step_classes`。仅见过短序列的计时不会用于这组长短序列。
- 试跑必须能按步号重放输入。短作业可能重复取样，估算只计入实际步数。跳读不会推进中间的优化器、学习率或断点状态。类别数超过 `repeats + 1` 时无法覆盖所有类别，自动试跑会跳过，原因是 `incomplete_step_coverage`。不确定长度规律时，保留默认配置。

TinyDecoder 的 `--length-cycle` 自动启用这种采样。`--prefix-probes` 只用于复现旧采样对照。[18 次本机训练](benchmarks/STEP_CYCLE.md)中，两个 112 步作业都以固定单 M5 最快。按周期试跑改善了预测误差中位数，最差误差增大。算上试跑，耗时比最快固定对照多 137.51%（中位数）。已有匹配缓存时多 1.75%。一次性短任务建议先用零秒试跑预算。

## 让试跑提前结束

**一次性短任务优先使用零秒预算。** 允许测量但希望减少无效试跑时，开启 `guard_probe_budget=True`。以下示例使用原生 Transformer，在缓存未命中时允许强制试跑，设置六秒软预算。

```sh
python examples/train_transformer.py --cluster --steps 64 --calibrate \
  --probe-budget-seconds 6 --guard-probe-budget --history-dir .training/probe-history
```

**首次试跑前**，同时启用秒数保护和本地历史时，协调节点检查最近最多五份合格的完整校准。为下一次校准预留三分之一的耗时降幅。默认情况下，若最快一次完整校准的耗时乘以 2/3 仍超过预算，就直接使用可行的单设备。报告会给出 `probe_history` 和 `skip_reason=historical_probe_over_budget`。这是经验估算，允许恰好等于预算的试跑。单条历史记录可以提醒预算不足。用多次校准一致性检查来选设备，仍需要至少两份独立校准。

如果已有合格的完整校准，运行上面的命令即可查看判断。需要从零复现时，可先在相同环境用同一历史目录跑一次 `--steps 8 --calibrate --probe-budget-seconds 60`。这次采集本身需要时间，日常短作业无需专门采集。若有匹配缓存，会优先按原有缓存规则处理。显式提供 `probe_cost_seconds` 时沿用用户估计。

**试跑过程中**，协调节点在派发下一组候选前检查已用时间。假设一共有三个候选，第一个实际花了 3.4 秒，剩余两个按相同速度还要 6.8 秒。六秒预算只剩约 2.6 秒，协调节点就停止试跑，按既有规则直接选择可用设备。多节点共用一次决策，不会中断正在运行的步骤。

- 预算只约束设备选择。估算可能偏高或偏低，第一次试跑本身也可能超过预算。默认关闭估算时仍逐项检查已花时间。手动选择、可用缓存与符合条件的历史推荐不需要重新试跑。
- 在原生 Transformer 示例查看 `budget_guard.checks` 和 `probe_timing`，TinyDecoder 对应字段位于 `device_selection.plan` 中。因估算提前结束时 `skip_reason` 为 `estimated_probe_over_budget`，已经用完预算时为 `seconds_budget_exhausted`。只有正秒数预算且进入试跑时才提供这些计时。
- `wall_seconds` 计入隔离进程的启动、试跑、退出以及等待全部主机返回。评分使用 `modeled_seconds`。例如正式任务可以在启动进程直接使用单个设备时，评分无需承担为隔离试跑额外创建进程的成本。
- 剩余候选可能更快，提前结束会错过完整比较的机会。未测完时，已测的部分计时只用于解释决策，不用于评分或更新缓存。正式训练若正常完成，仍可记录训练耗时，此时 `history_write.full_calibration` 为 `false`。

[两轮 30 次实测及复现方法](benchmarks/PROBE_HISTORY.md)分开计算有现成记录与专门采集校准时的成本。判断新试跑能否开始时，记录年龄按提交后时间加上正式训练耗时估算。超过有效期、已记录失败或时间异常都会限制可用证据。

**是否要给预测留余量？** 如果愿意承担最后一组试跑超时的风险，可用 `AutoDevices(..., guard_probe_budget=True, probe_budget_seconds=10.5, probe_forecast_tolerance_seconds=1.0)`。此时只有历史和实时预测可以放宽到 11.5 秒。实际已用时间达到 10.5 秒时，不再启动新候选。显式成本、收益门槛和超时统计沿用原预算。

两组实测都因此完成了比较，但分别超时 0.63 和 0.56 秒，最终都选了单 M5。建议保留默认值。在解压的源码目录用下面的命令回放完整记录，查看不同预算下是否可能提前停下。回放不启动训练。

```sh
python -B -S benchmarks/check_probe_boundary.py --replay-budget 10.5 --replay-tolerance 1 --prior-boundaries
```

## 缓存和历史给出不同建议时

默认情况下，有效缓存优先于多次校准复用。若希望命中缓存后仍核对历史，使用 `--require-calibration-agreement`，或在 `AutoDevices` 中设置 `require_calibration_agreement=True` 并向协调节点提供 `history_dir`。此选项已经包含多次校准复用。它保留手动选择、CPU 负载保护和满足条件的同预算实耗推荐。

协调节点使用同一份本地历史快照，要求至少两份成功完成的完整校准对候选组合和单设备基线给出一致结论，且收益足以覆盖波动。命中的原始缓存还须能匹配其中一份训练计时。缓存副本不增加票数。通过后来源为 `profiles`。未通过时按试跑预算处理，设为零可直接回退。此模式按一次任务评估新试跑成本，不能保证下一份校准与已有记录一致。

在能发现多个设备的主机上，可用随包的原生 Transformer 体验这条路径。示例自行生成数据。以下循环会付出两轮试跑成本，只用于验证，分别使用新缓存目录，以免第二次直接复用第一次的结果。已有足够历史时只需执行最后一条命令。

```sh
for run in 1 2; do
  python examples/train_transformer.py --cluster --steps 8 --history-dir .training/copy-selection \
    --calibrate --cache-dir ".training/copy-cache-$run"
done
python examples/train_transformer.py --cluster --steps 64 --history-dir .training/copy-selection \
  --cache-dir .training/copy-cache-2 --require-calibration-agreement --probe-budget-seconds 0
```

示例输出的 `selection` 是选择来源。检查 `profile_reuse.cache_status` 判断原始计时能否对应到当前历史，再看 `reason` 和 `trial_winners`。例如 `matched` 和 `profile_disagreement` 可以同时出现，表示计时来源已核对，但两次推荐不同。单设备主机直接运行。详细规则和对照见[多次校准一致性实测](benchmarks/CALIBRATION_AGREEMENT.md)。

**换步数后的失效规则**　启用本地训练历史后，同一工作负载在其他步数下记录的失败也会隔离之前的计时。对同一组设备，连续两次可比较的正式耗时都达到预测的 1.5 倍，或都不超过预测的一半，也会触发隔离。新测量可以恢复后续决策。只在另一个目录重新测量，不会让过去的原始计时文件重新生效。报告里可查 `history.reason` 与 `history.discard_cache`。手动选择仍有优先权。未指定历史目录时，单独的计时文件没有其他任务的失败信息。

**升级提示**　dev26 更新了 TinyDecoder 基准脚本和逐步计时的标识。旧的逐步计时记录无法区分校准批次是否出现重复，因此本版不会默认沿用。脚本摘要是该基准工作负载标识的一部分，旧版采集的缓存不会在新版基准中自动命中。从 `0.5.0.dev5` 起，设备缓存和训练历史使用 v4 标识。标识纳入解释器、安装环境、线程与设备可见性等信息。原有文件保留，旧标识不再命中。更换环境、模型、数据形状或负载后应重新积累记录。默认时效为一小时。正式训练记录从完成时算起。复用历史库内的校准时，按提交后时间加该次正式任务耗时估算年龄。试跑预算、跨步数复用和多份校准一致性检查采用相同的有效期，恰好到期仍可用。时钟回拨或连续记录中断时，不跨过异常记录恢复旧结论。未开启 CPU 检查或遇到其他负载变化时，应主动更新 `local_workload` 或 `--link-profile`。

## 跨步数失败后的恢复

在本机原生 Transformer 对照中，计时缓存推荐 CPU，断点保存在 MPS。自动续训保持 MPS，从第 8 步到第 12 步仅新增 4 批，随后重启新增 0 批，两次都没有试跑，训练与验证损失和连续运行完全一致。另一次在 8 步任务上触发检查点目录冲突，12 步任务拒绝复用旧缓存。在另一个目录完成 16 步校准后，18 步任务仍拒绝原文件，可以正常读取新文件。 这组结果来自 dev27 候选包，步骤与验收命令见[断点恢复](README.md#断点恢复)。

## CPU 负载变化

当训练机还会运行编译、数据处理等任务时，可在各主机安装 `python -m pip install ".[torch,load]"`，并在所有启动进程中显式开启 `check_cpu_load=True`。做 LoRA 微调时可安装 `".[lora,load]"`。默认不开启，原有依赖无需改变。下面的示例在本机生成数据，禁止额外训练试跑。

```sh
python examples/train_transformer.py --cluster --steps 16 --check-cpu-load --probe-budget-seconds 0 --history-dir .training/copy-load
```

有多个可选设备时，各主机分别采集三个约 40 毫秒的窗口。若启用了链路检查，等所有链路测完后再开始采样。报告中的 `cpu_load.hosts` 按主机编号给出逻辑核心数、忙碌时间占比和采样耗时。中位数不超过 35% 时为 `clear`，达到 55% 时为 `busy`。居中或同时出现轻载和繁忙窗口时为 `uncertain`。缺少 psutil、计数器停滞等情况为 `unavailable`。阈值是试验设置。检查只观察整台主机的 CPU，无法测量 GPU 利用率、显存或运行过程中每一次负载变化。

- 各主机均为轻载时，才能读取此前在轻载检查下获得的计时。开关两侧的训练历史分开保存。未检查的旧原始缓存无法用于开启检查的任务，反向可以读取。新试跑前后都确认轻载时才写入原始缓存。若记录正式训练历史，退出前还会复查负载。
- 其他情况下优先按数据根、根的额外开销和加速器可用性选择单设备，同等条件下优先选轻载主机。指定的手动组合继续生效。显式 `--calibrate` 仍可在秒数预算内试跑，但读数不合格时不保存新计时。
- 即使试跑预算为零，读负载也需要时间。试跑中途超出预算时，若已测过候选且开始时为轻载，会再检查一次当前负载。只有一个可用设备的自动路径直接运行。此开关不在训练中途增减成员。复现和边界见 [CPU 负载实测](benchmarks/LOAD_VALIDATION.md)。

[768 步切换实测](benchmarks/CPU_SWITCH_VALIDATION.md)使用已经推荐联合的缓存。两组 CPU 竞争时都改为单 M5，相对直接复用分别少用 9.08 秒和 10.96 秒。撤压后恢复联合。两份校准在这个预算下的建议恰好相反，若本来就有多个完整记录，可先核对是否一致。只为这两次切换专门获取两份校准，时间成本仍高于观察到的节省。

## 查看这次训练有没有写入历史

指定 `history_dir` 后，等 `membership = launch(...)` 返回，再读取 `membership.selection["history_write"]`。只有协调节点返回这个字段。原生 Transformer 示例和 TinyDecoder 基准在最终 JSON 的顶层提供同名字段。训练回调执行时，其他设备可能尚未退出，因此回调内的报告没有最终写入结果。

| `status` | 代表什么 | 如何处理 |
| --- | --- | --- |
| `recorded` | 本次训练计时已提交到 SQLite | `full_calibration=true` 表示本轮还保存了可供跨步数评估的完整校准。能否复用还取决于时效、设备、负载和多次计时的一致性 |
| `skipped` | 有意跳过本次写入 | 查看 `reason`。例如 `cpu_start_busy` 表示开始时繁忙，`cpu_after_training_uncertain` 表示结束时读数不稳，`only_device` 表示只有一个候选 |
| `failed` | 训练完成，但提交历史失败 | `storage_error` 时检查 Python 的 SQLite 支持、历史目录权限、磁盘空间和数据库占用。结果仍可使用 |

提前达标或从断点继续时，`TrainingJob` 和 `ctx.trainer()` 只累计这次实际完成的批次，包括有效标签数为零的批次。与申报步数不符时，跳过整次历史写入，返回 `partial_training` 和 `completed_steps`。例如从第 8 步续到第 12 步，执行了 4 步，不能作为完整 12 步的速度样本。自定义回调如果完全绕过 `ctx.trainer()`，启动器无法核对步数，仍按调用方申报的步数记录。原始试跑缓存和正式训练历史分别写入，`cache_written` 无法证明历史已提交。

## 首批分片与训练接入

只有在损失允许按样本独立切分时才考虑 `reuse_first_batch=True`。至少三次独立记录显示一致瓶颈后，最多移动全局批量的八分之一。运行时复查双方顺序、实际初始分配和微批上限，拒绝引入新 MPS 尾批形状。同方向连续两次没有降低首批最大计算耗时会暂停建议。通过 `history[0].partition_hint` 核对实际执行情况。[消融对照](benchmarks/ADAPTIVE_VALIDATION.md) 观察到退化，尚无稳定收益。

按节点固定设备时，例如在两台主机各选一个设备，可用 `AutoDevices(None, steps=steps, workload=key, fixed_devices=("mps", "cuda:0"), root_node=0)`。名称按原节点顺序给出，在对应节点需唯一匹配，不能同时指定 `fixed_ranks`。这条手动路径跳过试跑。

接入自有脚本时，向 `cluster.launch` 传入 `device_selection=AutoDevices(probe, steps=steps, workload=key, cache_dir=cache)`。从 `forest_p.cluster` 导入 `AutoDevices`。`probe(ctx, *args)` 是可由子进程导入的上下文管理器，创建独立训练状态并交出 `step(index)`。使用可重复的数据，避免写入正式检查点或消费原数据流。各节点的 `workload` 应一致并标识模型、优化器、精度、批量和输入形状。主机独有的线程配置放入 `local_workload`。固定数据主机可设 `root_node=0`。单机选中一个设备时，基准允许在启动进程执行训练以省去派生进程开销，通用 API 默认关闭这一选项。见 [TinyDecoder 接入示例](benchmarks/hybrid_decoder_scaling.py)。

使用 `--length-cycle` 时，基准会核对试跑实际覆盖的序列长度和提前告知的下一批长度。例如，只测过长度 1 的单步记录无法用于估算长度 1、128 交替的作业。

用 `from forest_p.diagnostics import model_compatibility` 导入静态检查，调用 `model_compatibility(model)` 查看参数共享、冻结、数据类型、分片风险和未压缩上下行字节估计。函数式算子无法从模块清单推断。基准的 `workers[].operator_routing` 另存实际记录到的选路信息，空记录无法证明专用内核已执行。

执行 [单机配对测试](benchmarks/compare_device_selection.py) 可分别得到整次作业和纯训练的耗时。它核对同一初值、数据和训练步数，并校验验证损失。详见 [P0 实测记录](benchmarks/P0_VALIDATION.md)。

还可以比较达到同一验证损失所需的整次任务时间。在准备好示例语料后运行下列命令。脚本执行 3 组共 21 次训练，每次最多 96 步。报告保留未达标项目，只用达标且通过逐点质量检查的对照计算差距。`quality_target.first_hit_seconds` 从训练开始计时，包含周期验证。比较包含进程启动、选择、写报告和退出在内的总时间请看汇总里的 `wall_s`。

```sh
python benchmarks/validate_quality.py --accelerator mps --output .training/time-to-quality
```

```sh
python benchmarks/compare_device_selection.py --steps 12 128 --output .training/selection-study
```
