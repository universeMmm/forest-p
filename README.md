# forest-p

forest-p 帮助个人和小团队用已有 Mac、NVIDIA GPU 和 CPU 训练 PyTorch 模型。可在单设备上学习算子路径，或让多个设备按实测速率和通信开销共同分担一个训练批次。多项独立实验也可以分配给不同设备同时运行。各入选设备需要能容纳完整模型副本。

当前开发版为 `0.5.0.dev54`，尚未发布到公共软件包仓库。可以直接从源码安装，也可以安装已验收的 wheel，用命令行生成脚本、训练、恢复和导出模型。

本版在单台 Mac 的 CPU 和 MPS 上复核。第五轮封存的通用 wheel 用于第六轮的[队列示例](#按批续跑独立实验)、第七轮的[两种批次计划对照](benchmarks/FINITE_SWITCH.md)和第八轮的[最低训练依赖复测](benchmarks/DEV54_COMPAT.md)。团队包的 `source` 为完整项目，`release` 保留原始安装包和回执。详见[交付与验证边界](benchmarks/DEV54.md)。双 Mac 的 Qwen 联训和 SSH 中断实测使用历史版本。Linux 和 Windows CUDA、整机掉线与稳定的多机提速仍待验证。

[第一次运行](#第一次运行) · [命令行训练与恢复](#命令行训练与恢复) · [非周期批次与历史](#非周期批次与历史) · [多机缩机恢复](#多机任务缩到原控制机) · [导出与推理](#导出权重用于推理) · [接入已有训练](#接入自己的训练脚本) · [实验分工](#选择串行并发或联合训练) · [多批训练如何选设备](#从空历史开始选设备) · [Transformers](#接入-transformers) · [断点恢复](#断点恢复) · [连接检查](#开始前检查远程设备) · [多节点](#多节点) · [验收记录](#验证与性能对照) · [路线图](FOREST_P_ROADMAP.md#执行计划)

**dev54 可在恢复前查看剩余批次。** 在原脚本和本地断点上运行 `forest-p plan train.py --resume --checkpoint-dir ./run`，查看原设备、已提交步数和剩余工作量。确认多机旧进程退出后，可使用 [dev53 引入的原控制机恢复](#多机任务缩到原控制机)。

| 你的任务 | 建议从这里开始 | 已有依据 |
|---|---|---|
| 一次短文本微调 | 先用一台 Mac | [六组 Qwen 对照](benchmarks/QWEN_MACS.md)中，双机耗时比各组最快单机多 40.71%（中位数） |
| 只有一台 Mac，想分批交付多份模型 | 先用[按批续跑](#按批续跑独立实验)保存每对种子的输出 | [八批 Qwen 对照](benchmarks/PAIR_QUEUE.md)中，固定安排总用时最短的是独立并发。先安排四批串行与并发再学习，相对默认学习的总用时差为 +0.90% |
| 有两台 Mac，需要多个独立种子 | 两台都能容纳模型时各跑一份 | [dev51 四组历史分工](benchmarks/QWEN_MAC_QUEUE.md)比最快单机串行节省 47.95%（中位数）。收集八次对照本身用了 219.49 秒 |
| 没有历史且要连续交付多批适配器 | 显式开启[双机学习模式](benchmarks/QWEN_COLD.md) | 前两批积累计时，后两批复用。四批八份适配器共用 58.51 秒，比最快固定单机串行节省 49.33%。尚未验证未知设备组合的收益 |
| 有 Linux 辅助机 | 查看[三机联训与恢复](#三机联训与恢复)和[三机任务分配](#三台主机如何分工) | dev50 的 M5、M4 与 Ubuntu CPU 记录只覆盖合成任务 |

## 首次安装前核对源码

如果拿到的是 Git 仓库或团队包的 `source` 目录，可在其中先执行一条命令。使用 Python 3.10 或以上，只需标准库，不训练或下载模型。请使用来源可信、保留原始换行符的 dev54 源码。

```sh
python3 -IBS benchmarks/check_dev54.py
```

`passed=true`、`records=15` 表示 118 个 Python 模块与实测版本的内容摘要一致，随源码保存的 15 份记录也全部通过[各自的验收程序](benchmarks/check_dev54.py)。它们覆盖两组变长任务、两种设备上的 Transformers 模板与必需主机恢复、双种子分工、Qwen 队列和队列中断恢复。其中六份来自第八轮，覆盖 PyTorch 2.7.0 下的训练命令、四个模板和三进程恢复。团队包内另有 `release/check_bundle.py`，可复核第五轮安装包和相应回执。

有 wheel 时可追加 `--wheel 路径` 核对模块、入口和依赖声明。`supplied_wheel.measured` 仅在文件与第六至八轮实测的通用 wheel 完全一致时为真。自行重建时包说明和许可证等元数据可能不同。回放无法验证你手边的设备，安装后请继续做训练自检。

## 第一次运行

在新的 Python 环境里，进入含有通用 wheel 的目录。首次安装依赖可能要联网。自检使用本地生成的数据，不下载模型或语料。

```sh
python -m pip install "./forest_p-0.5.0.dev54-py3-none-any.whl[torch]"
forest-p doctor --device cpu --train
```

从源码根目录安装时，第一行换成 `python -m pip install ".[torch]"`。若 shell 找不到 `forest-p`，用同一个解释器执行 `python -m forest_p doctor --device cpu --train`。只查看硬件用 `forest-p devices` 或原有的 `python -m forest_p`。仅安装基础包也能查看设备。

**成功标志**是 `passed` 为 `true`，`stage` 为 `complete`。自检用一个小型 Transformer 训练四步，另从第二步断点接续到第四步，核对两次结果和独立整批 CPU 参考。临时快照随自检清理。去掉 `--train` 只检查环境。要验证其他设备，明确指定 `--device mps` 或 `--device cuda:0`。指定设备不可用时返回非零退出码。

**需要固定环境时**，先对照[第八轮安装矩阵与复测命令](benchmarks/DEV54_COMPAT.md)。在一台 Apple M5 上，标准 CPython 3.10 至 3.14 的五个干净基础环境均可安装并离线复核。训练另测了 CPython 3.10.21 搭配 PyTorch 2.7.0、Transformers 4.51.0 和 PEFT 0.17.0，以及 3.13.14 的[交付环境](benchmarks/DEV54.md)。基础包可安装不代表任意解释器和第三方依赖的组合都能训练。

### 命令行训练与恢复

在空目录运行。`init` 创建可编辑的 PyTorch 线性回归示例。下面的五条命令可以分别在新的进程中执行。

```sh
forest-p init train.py
forest-p plan train.py --device cpu --steps 2
forest-p train train.py --device cpu --steps 2 --checkpoint-dir ./run --require-check
forest-p resume train.py --steps 4 --checkpoint-dir ./run --require-check --export-weights model.pt --output result.json
forest-p report result.json --verify-export model.pt
```

最后应显示 `source` 为 `checkpoint`、`resumed_from_step` 为 2、`optimizer_steps` 为 4、`quality_ok` 和 `export_verified` 均为 `true`。`--steps` 是总目标。恢复时沿用原设备，不再指定 `--device`。每次新实验请使用新的断点目录和输出文件。

- **使用自己的脚本**　在可信的 Python 文件里定义无参数的 `make_job()`，返回下文的 `TrainingJob`。可直接使用 [forecast.py](examples/forecast.py) 或安装 `[hf]` 后使用 [masked_gpt.py](examples/masked_gpt.py)。`plan` 也会执行文件顶层代码并调用工厂。将训练启动放在 `if __name__ == "__main__"` 中，避免导入时训练。
- **区分运行和验收**　提供 `compare(result, job)` 返回含 `quality_ok=True` 的有限 JSON 字典，并加入 `--require-check`。未提供核对函数时，成功运行的 `quality_ok` 为 `null`。检查在更新与写入断点之后执行，失败时不会出具成功报告。报告摘要只用来发现意外改动，不能证明来源。
- **自动选择**　省略设备会在本机选择一个设备，新试跑预算默认是 0 秒。可指定 `--probe-budget-seconds 1` 允许有限试跑。`--history-dir ./timings --workload data-v1` 允许记录和读取同类计时，要求提供核对函数。`plan` 只预览，实际运行重新决策。
- **恢复边界**　仅从可信目录读取快照。主脚本内容、种子和批次配置参与断点识别。若数据顺序、外部模块或配置发生变化，更新 `--workload`，从新目录开始。训练与恢复使用相同标识。自定义 `Checkpoints`、多种子或多机训练使用 Python 接口。

[独立接入与计时方法](benchmarks/INTEGRATION_GUIDE.md) · [原生 Transformer 示例](examples/train_transformer.py) · [变长微批与整批对照](examples/variable_decoder.py)

### 非周期批次与历史

[有限长度示例](examples/finite_decoder.py)使用 12 个固定批次，前五批长度都是 16，之后才出现 128 和 64。在解压的源码目录安装 `[torch]` 后运行下面的命令。每次演练请用新的目录。

```sh
forest-p train examples/finite_decoder.py --device cpu --steps 5 --checkpoint-dir finite-run --require-check
forest-p plan examples/finite_decoder.py --resume --checkpoint-dir finite-run
forest-p resume examples/finite_decoder.py --checkpoint-dir finite-run --require-check --output finite.json
forest-p report finite.json
```

预览中的 `checkpoint_cursor_hint` 应为 5，`remaining_hint.steps` 为 7，`counts` 为 `[1, 3, 3]`，按各档在原计划中的首次出现顺序统计。训练结束后再预览应为 0 步。预览读取可信快照，不构造模型或运行试跑。真正恢复时会重新检查断点、模型和优化器，以 `resumed_from_step` 为准。已完成任务仍需装载和验证，零步不代表零耗时。

给 `TrainingJob` 传入 `step_classes=(16, 16, 16, 16, 16, 128, 64, 16, 64, 128, 64, 128)` 即可声明每步的成本类别。使用正整数元组，覆盖总目标步数，跑前缀时也提供完整表。训练和恢复都校验这份表的摘要，实际样本和顺序由 `batch` 与工作负载标识保证。用 `job.local(...)` 或直接绑定 `AutoDevices(job.probe, ...)` 时，试跑按类别抽样，正式批次始终按顺序读取。类别多过试跑步数时不做部分排名。超过 101 类时恢复预览只列剩余总数和类别数。周期性任务继续用 [step_cycle](#按周期改变输入长度)，两种声明互斥。

```python
from examples.finite_decoder import make_job, compare

plan = make_job().local("finite-v1-with-reference", history_dir="times",
                        probe_budget_seconds=0, local_fallback="interval")
result = plan.run(check=lambda job, result: compare(result, job))
print(result.report["check"], result.selection["source"])
```

`run(check=...)` 的核对函数与 `run_seeds` 一样接收作业和训练结果，返回含 `quality_ok=True` 的有限 JSON 字典。核对计入正式运行时间。拒绝或异常会使这次计时失去推荐资格，已提交快照仍保留。将核对方式也计入工作负载标识。

命令行的 `plan` 和 `train` 可在 `--history-dir times --workload data-v1` 上加 `--local-fallback interval`。有同条件、同步数的手动对照时，要求每台至少两次，最近最多五次的区间分离且满足收益门槛才建立回退偏好。普通正式历史已足够推荐时优先用它。加 `--reuse-calibrations` 可用多份符合条件的完整校准，零预算也能读取。两项都只用于自动选择。直接指定设备仍可积累对照。使用相同的种子、脚本、依赖、输入版本、保存方式与线程数。脚本内的 `compare(result, job)` 参数顺序沿用 CLI 约定。

在本机 M5 的[第一轮候选包对照](benchmarks/FINITE_PLAN.md)中，复用已有手动区间时相对最快合格固定方案的用时差为 +0.32%（中位数）、+5.76%（最差）。[最终 wheel](benchmarks/DEV54.md#最终通用-wheel-的独立复测)用同一组任务复测，新环境为 +2.06% 和 +2.48%，常规自检后为 +1.30% 和 +16.71%。专门采集四条对照记录都没能收回成本。

**前几步很短，后半程变长时该怎么选？** 给出完整的 `step_classes`，避免试跑只覆盖开头的轻量批次。恢复时只要更改尚未执行的长度表，预览和启动就会拒绝旧断点。

[四种条件下的七路对照](benchmarks/FINITE_SWITCH.md)共做了 196 次留出训练。已有可比记录时，28 组中有 27 组选择了最快固定对照所用的设备，但只有 18 组用时在最快对照的 1.05 倍以内，最差一次多用 77.57%。计入额外采集的 34.379 秒后，四种条件下的区间方案都比零预算用时更长。建议保留日常成功运行的计时，单次短任务优先用已知的合适设备。

### 多机任务缩到原控制机

多机训练中途停止，如果原控制机仍能容纳完整模型，可以在它的原设备上继续。**先确认所有旧进程都已退出。** 新命令不会探测远端进程，也不会重连或终止辅助机。受监督的双 Mac 示例请使用[原控制器](benchmarks/QWEN_RECONNECT.md)，带 `.forest-p-ssh.json` 的目录会被通用入口拒绝。

以下[演示](examples/resume_root.py)只需要安装 `[torch]`，请在解压后的源码目录执行。它用本机两个逻辑节点模拟故障，不需要 SSH。`--interrupt` 仅在这个示例启动的辅助进程中触发退出，省略它可在第 2 步提交后正常结束。演示目录和导出文件必须是新路径。

```sh
python examples/resume_root.py --checkpoint-dir state --device cpu --interrupt
forest-p resume-root examples/resume_root.py --checkpoint-dir state \
  --device cpu --checkpoint-interval 2 --require-check \
  --export-weights recovered.pt --output recovered.json
forest-p report recovered.json --verify-export recovered.pt
```

恢复应从第 2 步开始，追加 3 步。其中一个批次完全被掩码，5 步合计只有 4 次优化器和学习率更新，包含 26 个有效目标。原控制机累计处理 32 个样本，已退出的辅助进程处理 8 个样本。再次执行恢复时改用新的输出路径，已完成任务只重新验证，`recovery.executed_steps` 应为 0。

**接入自己的任务。** 保持原模型、参数别名、数据顺序、随机种子、优化器、调度器及原控制机的微批配置。对 `cluster.launch` 或 `elastic.launch` 提交过的静态多进程任务，直接复用原 `TrainingJob` 和 `Checkpoints`。

```python
from dataclasses import replace

# job 含原 Checkpoints 和 dynamic=False。steps 表示包含已提交前缀的总目标。
result = replace(job, steps=total_steps).resume_root(device="mps")
print(result.report["resumed_from_step"], result.report["retired_samples_by_rank"])
```

| 情况 | 如何选择 |
|---|---|
| 由 `forest-p train` 启动的单设备任务 | 继续用 `forest-p resume`，沿用原脚本和已保存设备 |
| 保留原多机拓扑，或只减少部分末尾工作进程 | 继续用原启动器及 `Checkpoints(resume=True)`，减少工作进程需要 `allow_shrink=True` |
| 所有辅助进程退出，只留原控制机 | 用 `resume-root` 或 `job.resume_root()`，明确指定原设备，固定分片，不试跑，不读设备历史 |
| SSH 观察状态不明 | 保留原日志和断点，按[重连指南](benchmarks/QWEN_RECONNECT.md)核对。若接受重复计算风险，可考虑[独立副本](benchmarks/QWEN_ISOLATED.md) |

通过 `resume-root` 加载脚本时，配方的 `make_job()` 要返回 `dynamic=False` 且未绑定 `Checkpoints` 的任务。用 `--workload` 传入原来的 `Checkpoints.workload`，或定义 `checkpoint_workload(job)` 计算同一标识。两者都提供时必须一致。该标识需要覆盖外部输入、数据顺序和代码版本。新回执里的脚本摘要仅记录本次使用的脚本，无法验证旧 Python 启动器未记录的源代码。自定义模型类请从与原任务同名的模块导入，类的模块名也参与核对。

根进程原先必须为节点 0 的本地第 0 个工作进程。默认使用当前系统主机名。只有原启动器设置过自定义标识时，才传相同的 `--host` 或 `host=`。主机标识由调用方提供，不能作为物理身份认证。`--checkpoint-interval` 指定从第 1 步起计算的存盘间隔，默认 1，最后一步总会提交。原来省略了冻结参数时请加 `--omit-frozen` 并提供原基座。输出及导出放在断点目录外。

[dev53 双 Mac 实测](benchmarks/QWEN_ROOT.md)用三组 Qwen LoRA 作业比较第 16 步断流后两种恢复方式。双机重启与连续双机的模型和优化器状态一致。M5 单机续训 16 步的命令耗时中位数为 10.826 秒，双机为 16.188 秒，逐组节省比例的中位数为 33.59%。单机续训的最大验证损失差为 3.26 × 10⁻⁷，适配器字节发生了变化。这里保留了 SSH 主连接，且已核实进程退出。

缩机后仍沿用已提交的数据游标和原根随机状态，计算顺序和随机层轨迹可能有变化。提交单进程后缀后，继续使用单进程恢复。请参阅[安装验收与 Qwen 实例](benchmarks/RESUME_ROOT.md)。

### 导出权重用于推理

[单机示例](#命令行训练与恢复)的 `model.pt` 已经包含训练后的参数和持久化缓冲区。将它和生成的 `train.py` 复制到同一新目录，创建下面的 `predict.py` 并运行 `python predict.py`。不需要原始优化器或断点目录。

```python
import torch
from train import make_job

job = make_job()
model = job.model_factory().cpu()
weights = torch.load("model.pt", map_location="cpu", weights_only=True)
model.load_state_dict(weights, strict=True)
model.eval()
with torch.inference_mode():
    x, _ = job.batch(100, 0, 7, "cpu")
    print(model(x))
    print(job.validate(model))
```

在 Python 中，可以用 `from forest_p.training import export_weights`，在停止更新后调用 `export_weights(result.model, "model.pt")`。保存前检查数值，发布前用 CPU 重读并逐个核对张量。持久化状态仅支持初始化完成的普通稠密张量和简单模块元数据。张量放在 CPU 上，需要足够内存和支持硬链接的目标文件系统。架构、预处理、词表和非持久化状态需由相同配置重建。

| 需要保留的结果 | 训练或恢复时使用 | 重新使用 |
| --- | --- | --- |
| 完整模型权重 | `--export-weights model.pt` | 用同一模型结构严格加载，包含冻结参数 |
| Q/V LoRA 适配器 | `--export-adapter adapter` | [使用相同基座和 PEFT 加载](#用命令行微调并导出-qwen-适配器) |
| 训练进度与优化器 | `--checkpoint-dir run` | 用 `resume` 接续。精简断点要求两次均加 `--omit-frozen` |
| 训练报告与文件摘要 | `--output result.json` | `report result.json --verify-export 路径` 核对文件内容 |

两个导出选项互斥。权重和报告均需选择不存在的目标，先创建父目录。已有同名输出时终止。文件校验只比较字节和摘要，不反序列化权重。请自行确认报告和模型来源可信。质量回调应只读。训练结束后先运行核对函数，再导出，最后写报告。核对失败不会导出，已提交断点可能保留。导出与报告分别发布，报告写入失败时可能已存在完整模型。只保留报告无法恢复模型。

外部文件或数据来自动态配置时，可在脚本中提供 `workload_revision(job)`，返回能识别数据、标签顺序与超参数的非空字符串。它与 `--workload` 及原脚本摘要共同用于查找断点和历史。流程不变的旧脚本仍沿用原键。目标步数可以增加，不要把目标步数加入此标识。

**接下来按任务选择入口**

| 目标 | 入口 | 当前边界 |
| --- | --- | --- |
| 用已有脚本选设备和恢复 | [预览并训练](#从自己的脚本选择一台设备) | 单机单设备，同进程返回模型与最终决策 |
| 新任务没有设备计时 | [用实际工作积累历史](#从空历史开始选设备) | 每次提交只跑一批，初始设备顺序会影响成本 |
| 同一模型换种子重复训练 | [同一进程运行多次](#在同一进程跑多个种子) | 每次独立创建训练状态，逐一核对结果，按种子恢复 |
| 保留现有 PyTorch 模型 | [TrainingJob 示例](examples/train_transformer.py) | 每个参与者能按全局索引取得同一批数据 |
| 输入长度随训练步变化 | [周期变长与恢复](#按周期改变输入长度) | 训练与试跑共用批次，验证集保持固定长度 |
| 验证语言模型或分类模型 | [Transformers 示例](examples/train_hf.py) | 默认使用小型随机配置，支持本地权重 |
| 微调本地 Qwen | [短文本 LoRA 示例](examples/finetune_qwen.py) | FP32、Q/V 秩 8、标准 PEFT 适配器 |
| 决定哪些设备值得参与 | [TinyDecoder 对照](benchmarks/validate_selection.py) | 试跑有成本，可直接指定设备 |
| 从同一台机器的断点继续训练 | [使用上次的设备](#断点恢复) | 原设备需可用，恢复前多一次断点检查 |
| 辅助机可能缺席 | [可选主机示例](examples/optional_hosts.py) | 开始前确定名单，运行中不热插拔 |
| 同时运行几项实验 | [记录与复用示例](examples/experiment_history.py) | 只复用同环境的合格分工，支持[手动规划与执行](#多个实验如何分配) |

<details>
<summary>更多场景与成本对照</summary>

| 要做的事 | 建议从这里开始 | 需要考虑的成本 |
| --- | --- | --- |
| 在一台机器上跑一项短训练 | 先用一个设备，按[训练预算](#按训练预算选择设备)决定是否试跑 | [六组 Qwen 短微调](benchmarks/QWEN_VALIDATION.md)均由单 M5 最快。同机联合训练的耗时中位数多 25.58% |
| 模型很小，CPU 也能跑 | [只够试一台或不能试跑](#试跑预算只够一台或为零) · [比较全部单设备](#在本机快速比较单设备) · [手动对照](#小模型先测-cpu) | 零预算只限制新试跑。没有历史时，直接启动的设备未必最快 |
| 已在 CPU 和 GPU 分别跑过同一任务 | [只用已有记录选择设备](#用已有手动记录选择设备) | 每台至少两条可比记录。额外收集和补测都会增加用户的等待时间 |
| 数据放在另一台机器 | [设定根节点或迁移费用](#数据在另一台主机上时) | 每个物理节点填写一项开销，一次任务只收取根节点对应的一项 |
| 训练开始很快，中途变慢 | [按段查看实际分片和用时](#定位训练中途变慢的阶段) | [中段竞争对照](benchmarks/TRAINING_SHIFT.md)显示，两次固定联合运行中 CPU 每步分片都从约 16 缩小到 8 个样本，整项表现仍要看单设备对照 |
| 验证达标就停止 | 有独立种子的旧报告时，[先估计训练步数](DEVICE_SELECTION.md#训练可能提前结束时) | 没有可比记录时保留零预算对照。另跑一次长训练收集历史也要计费 |
| 重复训练，核对校准能不能回本 | [比较实际累计耗时](#核对多次训练有没有省时) | 先核对验证质量，把历史采集、计时过期和重测都算进去 |
| 已有校准历史，想减少再次试跑 | [启动前查一次预算和回本次数](#启动前预览设备和成本)，[核对直接复用](#直接复用历史校准)或[判断重测成本](#用历史误差决定是否再次试跑) | 两次校准完全同意时，收益也可能被高估。先保留零预算对照 |
| 想用 CPU 辅助主加速器 | [先测加速器独跑和联合](DEVICE_SELECTION.md#保留加速器并调整试跑长度)，保留零预算对照 | CPU 独跑将不参与选择，请先确认有合适的加速器 |
| 同一个模型换步数 | 可以沿用已有计时，先看[跨步数的误差](DEVICE_SELECTION.md#长任务是否值得试跑)。担心波动时用 [`--require-calibration-agreement`](DEVICE_SELECTION.md#缓存和历史给出不同建议时) 核对多份记录 | 两组 512 步 TinyDecoder 在 M5 和 CPU 联合时更快，[另两组有 CPU 竞争时](DEVICE_SELECTION.md#cpu-负载变化)单 M5 更快 |
| 一份 Qwen 基座试多个种子 | [同一进程连续微调](#同一基座连续微调)，每个种子导出独立适配器 | 默认逐次加载。复制缓存基座需要额外内存，[本机两轮](benchmarks/SERIES_VALIDATION.md)均更慢 |
| 在同一台机器上训练一批种子 | [从一组 CPU 任务开始](#选择串行并发或联合训练)，再比较已有记录 | 串行共用解释器。并发需要隔离随机状态，联合训练还要计入进程和通信成本 |
| 把独立实验分给不同设备 | [检查实验记录](#复用实验记录)，可加入[同进程串行](EXPERIMENT_GUIDE.md#把同进程串行加入调度)、[估算历史采集成本](EXPERIMENT_GUIDE.md#估算历史采集成本)或选择[备用分工](EXPERIMENT_GUIDE.md#历史不足时使用指定的备用分工) | [此前 8 组对照](benchmarks/SERIES_VALIDATION.md)中，CPU 与 M5 独立并发有 6 组最快，采样常驻内存峰值也最高。内存有限时可限制并发任务数 |

[安装与准备](#安装与准备) · [选择本机设备](#从自己的脚本选择一台设备) · [多种子训练](#在同一进程跑多个种子) · [调度分工](#选择串行并发或联合训练) · [正式选择报告](#查看正式训练的选择和实耗) · [启动前预览](#启动前预览设备和成本) · [累计耗时](#核对多次训练有没有省时) · [设备选择](#按训练预算选择设备)

</details>

### 接入自己的训练脚本

`from forest_p.training import TrainingJob` 提供统一入口。下面的函数由应用提供。完整可运行版本见 [train_transformer.py](examples/train_transformer.py)。

```python
from forest_p.training import TrainingJob

job = TrainingJob(build_model, build_optimizer, batch, loss,
                  steps=20, batch_size=16, microbatch_size=4,
                  normalization="tokens", validate=validate, seed=42)
result = job.run(device="cpu")
print(result.report["optimizer_steps"], result.validation)
```

`build_model()` 每次创建新模型，`build_optimizer(model)` 在设备放置后由 rank 0 调用。`batch(step, start, stop, device)` 根据从 0 开始的步号和左闭右开样本区间返回本地数据。`loss(model, data)` 默认返回样本平均损失，选择 `tokens` 时返回损失总和与有效目标数。可选的 `validate(model)` 只在 rank 0 执行，调用期间使用评估模式并关闭梯度。

集群中用 `job.run(ctx)`，将同一个 `job.probe` 交给 `AutoDevices`。训练和试跑共用工厂与更新逻辑。回调应能被子进程导入，不应写入外部状态或消费共享迭代器。使用独立进程，避免其他线程同时访问默认随机数生成器。

### 从自己的脚本选择一台设备

已有 `TrainingJob` 时，先用 `job.run(device="cpu")` 跑一个固定基线。要看设备预览、拿到选择理由或按断点继续，可用同一份模型和批次函数调用 `job.local(...)`。

```python
plan = job.local("forecast-data-v1-seed42", probe_budget_seconds=0)
preview = plan.preview()
print(preview["source"], preview["selected_ranks"])
result = plan.run()
print(result.report["devices"], result.validation, result.selection["source"])
```

`preview()` 不构造模型或写文件。若返回 `pending`，要等实际试跑后才能确定设备。`run()` 会重新评估，返回同进程中的模型、优化器、验证结果和最终决策。`probe_budget_seconds=0` 禁止新试跑。省略该参数时沿用原有步数预算，默认不会为四步示例比较全部候选。手动对照用 `job.local(key, device="cpu")` 或 `device="mps"`、`"cuda:0"`。

**先在目录外跑一次。** 安装 `.[torch]` 后，可把 [forecast.py](examples/forecast.py) 和 [local_entry.py](examples/local_entry.py) 放到同一空目录，在该目录中执行下面三条命令。也能在源码的 `examples` 目录执行。每轮从新的断点目录开始。

```sh
python local_entry.py forecast --preview-only
python local_entry.py forecast --device cpu --steps 2 --checkpoint-dir ./forecast-run
python local_entry.py forecast --resume --steps 4 --checkpoint-dir ./forecast-run
```

最后一条命令应显示 `source` 为 `checkpoint`、`resumed_from_step` 为 2、`check.quality_ok` 为 `true`。这里 4 是包含已完成步数的总目标。安装 `.[hf]` 并复制 [masked_gpt.py](examples/masked_gpt.py) 后，将 `forecast` 换为 `masked_gpt`、换一个目录即可验证带掩码的 GPT-2。两份脚本使用合成数据和独立整批参考，无需下载权重。

```python
from dataclasses import replace

key = "forecast-data-v1-seed42"
start = replace(job, steps=2).local(key, device="cpu", checkpoint_dir="./trial-1")
start.run()
continued = replace(job, steps=4).local(key, checkpoint_dir="./trial-1", resume=True).run()
print(continued.report["resumed_from_step"], continued.selection["source"])
```

使用稳定的任务名，覆盖数据顺序、模型、种子、优化器和影响计时的设置。恢复时省略 `device`，沿用断点设备。若已有 `job.checkpoints`，请直接使用该配置。`job.run(device=...)` 的独立断点继续用原接口恢复。多设备联合、缩减成员或多台主机使用 `cluster.launch`。详见[本地选择约束](DEVICE_SELECTION.md#在自己的脚本中选择本地设备)和[实测与复核方法](benchmarks/LOCAL_ENTRY.md)。

### 在同一进程跑多个种子

模型小、实验多时，先试一次进程启动完成多个独立种子。`run_seeds` 每次重新创建模型、优化器和调度器，按输入顺序运行。下面的时序预测只需 `torch` 依赖，GPT-2 需要 `hf`。在源码根目录执行。

```sh
python examples/local_series.py forecast --seeds 17 18 19 --device cpu
python examples/local_series.py masked_gpt --seeds 17 18 19 --device cpu
```

在自己的 Python 脚本中，`check` 接收当前种子的训练配置和训练结果，返回含 `quality_ok` 的 JSON 字典。可在回调中核对独立参考、验证门槛或导出模型。下面在 `examples` 目录使用已有的[整批核对函数](examples/forecast.py)。

```python
import forecast

plan = forecast.make_job().local("forecast-series-v1", device="cpu")
seeds = [17, 18, 19]
print(plan.preview_seeds(seeds))
rows = plan.run_seeds(seeds, check=lambda job, result: forecast.compare(result, job))
for row in rows:
    print(row["seed"], row["devices"], row["run_seconds"], row["metrics"]["validation_difference"])
```

仅当 `quality_ok` 为 `True` 且返回值可编码为有限 JSON 时才继续。回调结束后，库只保留指标和设备决策。不要自行持有旧模型。时间包含核对工作，进程启动和依赖导入另计。省略 `device` 可逐次自动选择，首项与后续项使用不同的历史和缓存。重复种子或低 32 位相同的种子会在训练前被拒绝。

**从不同进程继续。** 首次使用新目录。下列命令分别保存到第 2 步、恢复到第 4 步，已完成的任务再次恢复只做验证和核对。

```sh
python examples/local_series.py forecast --seeds 17 18 19 --device cpu --steps 2 --checkpoint-dir ./series-run
python examples/local_series.py forecast --seeds 17 18 19 --resume --steps 4 --checkpoint-dir ./series-run
```

每个种子有独立断点。默认要求全部种子已有断点。若前一次运行中断，只有前几项已保存，可以用 [`--start-missing`](benchmarks/LOCAL_SERIES.md#中断后继续训练) 启动未提交过断点的尾部任务。该选项允许从头计算缺失的尾部，启用前请确认没有误删断点。详见[进程复用、历史成本与实测方法](benchmarks/LOCAL_SERIES.md)。

### 从空历史开始选设备

只跑一次、已经知道用哪个设备时，可以[直接指定](#从自己的脚本选择一台设备)。如果还要做多批同类实验，希望每次训练都为下一批提供依据，可用下面的变长 Transformer 示例。每批训练两个独立种子，依赖 `torch`，只需 CPU 即可试用。

```sh
python examples/start_series.py --history-dir ./decoder-times --seeds 17 18 --remaining 4
python examples/start_series.py --history-dir ./decoder-times --seeds 17 18 --remaining 4 --mode learn
python examples/start_series.py --history-dir ./decoder-times --seeds 19 20 --remaining 3 --mode learn
```

第一条命令只预览，后两条各执行一批。`--remaining` 是包含本批的剩余批数。要比较两台设备，从第一条命令开始把 `--devices cpu mps` 加到每次调用中。没有历史时先用排在第一位的设备。若想固定使用 MPS，可在相同设备列表下指定 `--mode fixed --fixed mps`。

看 `decision.action` 判断本批会做什么，`report.quality_ok` 判断两项工作是否都合格。`compare` 会把本批交给尚无记录的另一台设备，可能多花时间。`confirm` 会用本批补足证据。两种动作均只运行这批真实任务。普通 `history.execute` 的行为不变。详见[从零开始的决策和计时对照](benchmarks/SERIES_START.md)及 [Python 接入](EXPERIMENT_GUIDE.md#用实际任务积累串行计时)。

### 选择串行、并发或联合训练

**安装包中的双种子入口。** 在空目录执行以下命令。也可以用自己的可信脚本替换 `pair.py`，定义 `make_job()` 与 `compare(result, job)`。第一步预览只读取历史，第二步显式执行两份任务，最后按种子核对导出的权重。

```sh
forest-p init pair.py
forest-p experiments pair.py --seeds 17 18 --workload demo-v1 --history-dir timings --export weights
forest-p experiments pair.py --seeds 17 18 --workload demo-v1 --history-dir timings --run learn \
  --export weights --export-dir models --output pair.json
forest-p report pair.json --verify-export models
```

默认按具体种子隔离。数据规模和检查不受种子影响时，从第一批起都加 `--interchangeable`，后续可换新种子复用计时。有一台可见加速器时每次加 `--accelerator mps` 或 `--accelerator cuda:0`。手动选择用 `--run cpu`、`--run accelerator`、`--run parallel` 或 `--run joint`。独立并行时第一个种子在加速器、第二个种子在单独 CPU 进程。联合训练时两台设备共同训练一个种子，再运行下一个。`--run auto` 需要已有合格计划。每次导出使用新目录和新回执名。

[候选包六组时序预测对照](benchmarks/EXPERIMENT_CLI.md)均选择 CPU 串行，相对最快固定方案的命令耗时差距中位数 +0.36%，最差 +12.24%。[最终 wheel 复测](benchmarks/DEV54.md#最终通用-wheel-的独立复测)为 +1.04% 和 +9.14%。单独采集计时的额外成本没有回收。对于 [Qwen 微调脚本](examples/qwen_job.py)，可改用 `--export adapter`，再用 `python examples/verify_qwen_experiments.py pair.json models` 重建本地基座并逐个核对适配器。需要设置 `FOREST_P_QWEN_DIR`。

#### 按批续跑独立实验

在当前源码或 `forest-p-0.5.0.dev54-queue.zip` 的解压目录中，安装 dev54 通用 wheel 和 `torch` 依赖。用[队列脚本](examples/pair_queue.py)先交付两个种子，关闭进程后继续。每次使用相同的脚本、版本、线程数、工作量标识和完整种子列表。以下四个种子的训练规模和质量检查相同，显式允许共享计时。

```sh
python -IB examples/pair_queue.py examples/forecast.py --queue study --workload forecast-v1 --seeds 17 18 19 20 --interchangeable
python -IB examples/pair_queue.py examples/forecast.py --queue study --workload forecast-v1 --seeds 17 18 19 20 --interchangeable --run --max-pairs 1
python -IB examples/pair_queue.py examples/forecast.py --queue study --workload forecast-v1 --seeds 17 18 19 20 --interchangeable --run --resume
```

第一条命令只查看进度。第二、三条各交付一批。完成后再次执行第三条会核对全部导出并报告 `submitted=0`。通过结果中的 `pairs[].folder` 找到每批的 `receipt.json`、`models` 和封存的 `history`。只有已提交的批次能为下一批提供计时。输入、基座、辅助代码或环境变更时，更新 `--workload` 或 `--environment`，使用新目录。

进程意外退出后，先运行第一条命令。若 `pending` 非空，请确认旧工作进程都已停止并备份整个队列。确需重算时给第三条命令加 `--retry-uncommitted`，整对种子将写入新目录。旧尝试保留供核对。已提交文件损坏时会拒绝续跑，需要可信备份。单模型的逐步恢复使用 [train 和 resume](#命令行训练与恢复)。

有可用的 Apple GPU 时，可以在新队列的每次调用中加上 `--accelerator mps`。若已有明确的初始分工，可用 `--first cpu parallel parallel cpu` 指定前四批，提供至少五对种子观察后续学习。每批都交付模型，初始四批的耗时也计入总时间。详见[八批预训练对照和中断复测](benchmarks/PAIR_QUEUE.md)。

在一台 M5 上，后四批默认学习选择独立并发 0 次，手动起步后选择 4 次。逐批相对最快固定分工，两种路径的用时差中位数与最差值分别为 +0.91% / +6.24% 和 +2.05% / +9.09%。每条路径有 16 份适配器通过独立重载。短程样本不足以证明稳定提速，默认策略保持不变。

#### 更多分工示例

同一模型换两个种子，怎样让两个结果都更早出来？先用一组真实任务记录耗时，再查看下一组的候选。以下示例只需要 CPU 和 `torch`，在源码目录中执行。随机状态、模型和优化器按种子重建，每个结果都与整批 CPU 训练核对。

```sh
python examples/schedule_seeds.py forecast --seeds 17 18 --history-dir ./timings --mode series-cpu
python examples/schedule_seeds.py forecast --seeds 19 20 --history-dir ./timings --mode inspect
```

看输出的 `plan.selected` 和 `confirmation`。前者为空表示当前没有可执行计划。后者给出一次待确认的串行方案时，可用下一组任务执行 `--mode confirm`，然后重新查看计划。它会实际训练这组种子。不要为确认再跑一次同一组任务。`--mode auto` 只执行已获准的方案，计划为空时返回诊断。

有一台 MPS 加速器时，从第一条命令起都加 `--accelerator mps`，还可记录 `series-accelerator`、`parallel` 和 `joint`。`joint-shared` 单独测量复用联合工作进程的耗时。换成 `masked_gpt` 可用 `hf` 依赖离线训练小型随机初始化 GPT‑2。详见[逐步操作与实测复核](benchmarks/SEED_SCHEDULING.md)和 [SeedSeries 接口](EXPERIMENT_GUIDE.md#比较多台设备上的串行方案)。需要断点时用上节的 `run_seeds`。

### 在评估代码中启动训练

dev36 修复了从 `torch.no_grad()` 或 `torch.inference_mode()` 启动训练时，步数前进而权重没有更新的问题。`TrainingJob` 和试跑会在建模与更新期间开启梯度，验证仍关闭梯度。直接使用 `HybridTrainer` 时，请在推理模式外创建可训练参数。

**曾从评估回调启动过旧版训练的用户**，请先核对一次有效更新后的权重和优化器状态。若确认漏掉了更新，从可信断点重新训练。新版本无法补回旧断点里缺失的更新。若试跑也在关闭梯度的环境中运行，请另用新的历史和缓存目录。详见[修复前后对照和复核方法](benchmarks/TRAINING_CONTEXT.md)。

```sh
python -B benchmarks/validate_training_context.py --device cpu --output context-cpu.json
python -B -S benchmarks/validate_training_context.py --check context-cpu.json
```

#### 跨步使用自动混合精度

dev37 修复了外层 `torch.autocast` 跨越多个训练步骤时，前向计算可能重复使用旧权重的问题。CPU BF16 复现中，三步 SGD 后的权重从错误的 1.5 恢复为 0.875。旧版用户请先检查训练损失与权重更新，受影响的作业从可信断点重跑。直接、同进程和子进程的[复现与适用范围](benchmarks/SINGLE_LAUNCH.md#为什么要重新核对权重)均有说明。此项未验证 CUDA 混合精度。

```sh
python -B benchmarks/validate_autocast.py --device cpu --output autocast.json
python -B -S benchmarks/validate_autocast.py --check autocast.json
```

#### 定位训练中途变慢的阶段

在源码包根目录执行。第一条命令以 CPU 运行 5 步，按每 2 步记录一段，每批 7 个样本。第二条命令还会核对动态分配、断点续训和重复恢复。

```sh
python -B examples/train_transformer.py --device cpu --steps 5 --timing-window-steps 2
python -B benchmarks/validate_training_windows.py --device cpu
```

- 在自己的代码中传入 `TrainingJob(..., timing_window_steps=2)`。读取主进程的 `result.report["timing_windows"]`，示例的三段为第 1–2、3–4、5 步，`samples_by_rank` 分别为 `[14]`、`[14]`、`[7]`。分片变化时，使用各个 rank 真正处理的样本数。每段都记录 `optimizer_steps`，按有效目标归一化时还记录 `valid_tokens`。完全被掩码的批次仍占一个批次序号。
- 每段的 `training_seconds` 包含学习率调整、等待其他训练进程、提交检查点与主设备末次同步，排除模型构建、开始时的检查点读入和最后验证。计时只覆盖本次启动新增的批次，`first_step` 和 `last_step` 沿用从 1 开始的全局批次序号。已完成任务再次恢复时返回空列表。试跑不采集分段，检查点也不保存分段。
- 配置了分段并提供验证回调时，主进程单列 `result.report["validation_seconds"]`。它包含评估模式切换、验证回调、恢复训练模式与末次设备同步。示例加 `--trace-startup` 后可读 `startup.validation_s`。验证已计入进程总时间，汇总时只计一次。
- 默认关闭。每个区间边界都同步一次主设备，区间太短可能改变吞吐。示例把区间大小放入选择器的 `workload` 标识，自己的脚本使用计时历史时也应区分。多设备可用 `python -B benchmarks/validate_training_windows.py --cluster` 在本机全部已注册设备上验收。需要每台设备能放下一个完整副本。

对于已经跑完的 TinyDecoder，直接用 `python -B -S benchmarks/check_training_shift.py --report /path/to/run.json` 检查带 `--target-loss` 的原始结果。它使用已有验证边界，不会重新训练。[训练中段的负载对照](benchmarks/TRAINING_SHIFT.md)解释了如何对照每段实际用时、CPU 样本数和试跑预测。

#### 核对迁移前后的结果

参照[接入检查和差异排查](benchmarks/INTEGRATION_GUIDE.md)，先让原训练脚本和 `TrainingJob` 从同一初始权重出发，各跑相同的两批样本。使用独立的模型和优化器对象，关闭 dropout、随机增强等干扰，记录原脚本每步的平均损失。以下两个[完整示例](examples/compare_training.py)用 CPU 整批 PyTorch 对照微批为 2 的作业。第一个需要 `.[torch]`，第二个需要 `.[hf]`，都使用本地生成的数据。

```sh
python examples/compare_training.py --model transformer
python examples/compare_training.py --model bert
```

已有脚本能直接传入完成训练的对象，不需要再次提交任务。下面的 `result` 是 `job.run` 返回的主节点结果，`original_*` 来自原脚本。

```python
from forest_p.validation import check_training

check = check_training(result, reference_model=original_model,
                       reference_optimizer=original_optimizer,
                       losses=original_step_means, validation=original_validation)
print(check)
```

- 按有效目标归一化时，另传 `valid_tokens=[...]`，每步一个整数。全掩码步填 0，对应的平均损失填 `None`。使用学习率调度器时还要传入 `reference_scheduler`。
- 核对项包括每步损失、更新次数、标量验证指标、参数名和共享关系、模型和优化器的 `state_dict` 及调度器状态。使用相同类型的优化器，参数分组与超参数必须一致。两个模型、优化器和调度器的状态张量不能跨运行共享存储。形状、类型和整数计数要一致，其余浮点数使用 `atol=1e-6`、`rtol=1e-5`。失败时异常指出差异所在，成功时返回差值摘要。小配置 BERT 的整批参考直接读取原生模型的 loss。
- 该工具逐个把已实例化的稠密张量复制到 CPU，适合小样本接入检查。它不检查未写入状态字典的临时缓冲区，也无法发现两边共用的错误标签或数据处理逻辑。通过只说明这次结果一致，仍需设置自己的验证质量标准。

### 接入 Transformers

forest-p 可以训练原生 PyTorch Transformer，也提供 Hugging Face Transformers 模型适配器。下表区分已经跑过的任务和仍待验证的范围。

| 模型 | 已验证的任务 | 证据范围 |
| --- | --- | --- |
| `torch.nn.Transformer` | 序列复制、微批累积、断点续训 | [本地示例](examples/train_transformer.py)与整批参考 |
| BERT、GPT-2 | 单标签分类、下一词元预测 | 随机小配置，[整批参考对照](tests/python/test_hf_adapter.py)与[分段恢复](benchmarks/HF_TEMPLATES.md) |
| Qwen2、Qwen2.5 | 下一词元预测、Q/V LoRA 微调、恢复、导出和重载 | 小配置及[本地 Qwen2.5-0.5B 预训练权重](benchmarks/QWEN_VALIDATION.md) |
| Llama、DeepSeek-V2 / V3 | 因果语言模型的前向和梯度 | CPU 小配置，未验证完整预训练权重 |

**从安装包生成可修改的脚本。** 在新的工作目录使用 `[hf]` 可选依赖即可生成和训练 `bert`、`gpt2`、`qwen2`。下面的 `qwen2-lora` 还需要 PEFT，安装 `[lora]` 已包含前述依赖。四个模板使用随机小配置和合成输入，训练不下载模型。保留脚本以便恢复。

```sh
python -m pip install "./forest_p-0.5.0.dev54-py3-none-any.whl[lora]"
forest-p init tiny.py --template qwen2-lora
forest-p train tiny.py --device cpu --steps 2 --checkpoint-dir state --omit-frozen --require-check
forest-p plan tiny.py --resume --checkpoint-dir state --omit-frozen
forest-p resume tiny.py --checkpoint-dir state --omit-frozen --require-check --export-adapter adapter --output run.json
forest-p report run.json --verify-export adapter
```

在第 2 步，整个批次的标签都被忽略，因此只做过 1 次更新。恢复到第 4 步后累计 3 次更新，BERT 有 13 个有效分类标签，因果语言模型有 62 个有效预测。其余三个模板去掉 `--omit-frozen`，将 `--export-adapter adapter` 换成 `--export-weights weights.pt` 并用相同文件核对导出。小模型的 LoRA 适配器需要与原随机种子和配置一致的基座。

**换成自己的数据。** 在生成的脚本中替换 `make_job()` 内的行数据和长度，更新 `workload_revision()`、验证数据和 `compare()` 的独立参考。[`TokenBatches`](python/forest_p/_token_batches.py) 接受可按整数下标访问的数据集，按全局批次填充，自动提供非周期长度表。只读取当前分片，尾批空位不计入损失。数据集的词元内容、分词器和基座版本应另行绑定，长度摘要不包含这些值。详见[列约定与验证](benchmarks/HF_TEMPLATES.md)。

想直接读取本地 UTF-8 文本，可在源码包运行 `forest-p train examples/byte_lm.py --device cpu --require-check`。[短文本示例](examples/byte_lm.py) 使用随机小 GPT-2 和字节词表，默认读随包文本，可指定训练和验证文件，每行至多 254 字节。

**从源码包运行其他示例。** 通过 `TrainingJob` 调用模型。Hugging Face `Trainer`、QLoRA 和任意第三方自定义架构均未做通用兼容性验收。以下命令使用随机小配置和合成输入。

```sh
python -m pip install ".[lora]"
python examples/train_hf.py --model bert
python examples/train_hf.py --model gpt2
python examples/train_hf.py --model qwen2 --lora --save-adapter .training/qwen-demo
```

首轮在 PyTorch 2.15.0、Transformers 4.57.6、PEFT 0.18.1 上测试。BERT 做单标签分类。GPT-2、Qwen2、Llama、DeepSeek-V2 和 V3 做下一词元预测。从 `forest_p.hf` 导入 `classification_loss` 或 `causal_lm_loss`，与 `normalization="tokens"` 配合使用。分类时计数为有效标签数。语言模型传入未平移的标签或 `input_ids`，适配器负责平移一次、排除 `-100` 和跨越 padding 的预测对。DeepSeek 小配置只覆盖交叉熵、门控与专家梯度，未验证负载均衡损失或专家并行。

使用本地 [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) 的 safetensors 权重和分词器时，以真实目录替换下方路径。训练与验证文件每行一个 UTF-8 文档。示例检查冻结权重摘要，保存适配器后用新基座重载并核对预测。输出目录须为新路径。

```sh
python examples/finetune_qwen.py --model-dir /path/to/Qwen2.5-0.5B \
  --train examples/data/forest-train.txt --validation examples/data/forest-valid.txt \
  --output .training/qwen-local --steps 4 --batch-size 2 --microbatch-size 1 --max-length 32
```

多设备 LoRA 可显式设置 `TrainingJob(..., frozen_base=True)`。优化器仅接收可训练参数。所有参与者先核对冻结参数摘要和共享关系，随后只同步可训练参数与全部缓冲区。使用 PyTorch 跟踪的写入方式，不可从 `.data` 或外部存储修改基座。解冻前请启动新会话。默认仍同步完整模型。

需要恢复微调时，首次运行给上面的命令加 `--checkpoint-dir .training/qwen-progress --checkpoint-interval 2`，重启时沿用该目录，增加 `--resume` 并更换 `--output`。示例把训练顺序、分词结果与配置纳入标识。检查点保留优化器与随机状态，省略冻结基座。实测 Qwen2.5-0.5B 第 4 步快照为 6.51 MiB，从第 2 步恢复后与连续训练的适配器摘要和逐步损失相同。导出的 PEFT 适配器用来加载模型，继续训练使用检查点。

**精简断点仍需要原始基座。** dev51 在装载前重新计算本机冻结参数摘要。精简快照不会写回这些参数，恢复时通过 PyTorch 版本、存储、别名、形状及优化器检查后，协调机在同一次启动中省去第二遍扫描。辅助机仍独立校验。完整快照会覆盖冻结参数，加载后再与保存的摘要核对。若回调修改基座，训练会中止。已提交的快照和磁盘格式保留。

**单机恢复时沿用原设备。** 从首次训练起使用 `--cluster` 和 `--checkpoint-dir`，只用一台机器上的一个设备。首次可指定 `--device cpu`、`--device mps` 或 `--device cuda:0`。重启时增加 `--resume --device auto`，按断点恢复原设备。直接调用单机训练的旧快照与本入口使用不同的拓扑记录，不能混用。手动指定设备时仍会检查拓扑。若已达到总步数，本次新增训练批数为零，仍会验证并导出。

下面的[恢复验收脚本](benchmarks/validate_qwen_resume.py)在临时目录比较连续训练两步、训练一步、恢复到两步以及重复恢复。每次都导出并重新加载 PEFT 适配器，检查冻结参数、有效 token、逐步损失、验证结果和适配器摘要。需要本地基座和 `.[lora]` 依赖。默认用 CPU。对照要求可逐次精确复现，无法确定性重放的设备可能无法通过。

```sh
python -B benchmarks/validate_qwen_resume.py --model-dir /path/to/Qwen2.5-0.5B
```

如需同时比较保留冻结参数的完整快照，增加 `--include-frozen`。两份 0.5B 模型的 FP32 完整快照合计约需 4 GB 额外磁盘空间，运行中还需容纳模型、优化器和加载副本。正式微调推荐默认的紧凑快照。`report.json` 中 `route.selection_seconds` 是选择设备所用时间，自动恢复会先读取并核对快照。恢复训练的工作进程仍会完整校验。

想判断微调是否值得加一台机器，可以使用 [Qwen 对照脚本](benchmarks/qwen_cluster.py)。单机可先指定 `--mode single --devices mps`、`--mode single --devices cpu` 和 `--mode local-pair --devices mps cpu`，分别写入三个文件。[结果核对脚本](benchmarks/compare_qwen_cluster.py) 会检查基座、初始适配器、分词后输入、有效 token、每步损失及验证质量，再比较耗时。同机两个进程只能验证本地协作。物理双机需在两台可信主机分别启动，详见[完整命令和测量边界](benchmarks/ADAPTIVE_VALIDATION.md#预训练-qwen-微调)。

在两边加载完整模型前，可先用 [Qwen 预检](benchmarks/QWEN_PREFLIGHT.md) 核对分词结果、训练与检查点设置、设备运算以及权重形状和文件摘要。预检会读完整权重，不构造模型，也不读写训练检查点。以下命令在同一台 Mac 上启动两个本地进程。需要分别演练两条启动命令时，可使用仅限预检的 `--mode loopback`。通过后仍需实测显存占用和训练质量。

```sh
python benchmarks/qwen_cluster.py --preflight --mode local-pair --devices mps cpu --model-dir /path/to/Qwen2.5-0.5B --output qwen-inputs.json
```

双端正式训练会先核对输入和设置，再加载权重。两端请使用相同版本的脚本。若日志出现 `settings disagree`，先核对括号中列出的字段。出现 `missing_keys` 时应重新核对原始基座，脚本会拒绝把随机补齐的权重用作冻结基座。

### 同一基座连续微调

使用 `.[lora]` 和本地未量化的 Qwen2 或 Qwen2.5。目录中应有 safetensors 基座和分词器。请将旧适配器单独存放，含 `adapter_config.json` 的基座目录会被拒绝。以下命令在一台 Mac 上依次微调两个独立的 Q/V 秩 8 适配器。也可以使用 `--device cpu`。输出目录须为新路径。

```sh
python examples/repeat_qwen.py --model-dir /path/to/Qwen2.5-0.5B \
  --device mps --seeds 737 738 --steps 2 --output .training/qwen-series-example
```

- 同一进程只分词一次。每次训练重新初始化适配器、优化器和随机状态，从第一行重新取数据。种子至少两个，低 32 位须互不相同。示例使用小型文本，可以指定 `--train`、`--validation` 和 `--max-length`。
- 示例逐次核对冻结参数和适配器更新。全部成功后才发布 `report.json`、`seed-737/` 和 `seed-738/`。报告有加载次数、训练损失、验证结果和参数摘要。连续任务没有断点续训功能。需要恢复单项任务时用上面的 `finetune_qwen.py`。
- 默认逐次加载本地权重。加 `--reuse-base` 会保留 CPU 基座，再为每个任务复制全部参数和缓冲区。以本机时间和内存测量决定是否开启。

自写脚本可将 [`QwenLoRAFactory`](python/forest_p/hf.py) 传给 `TrainingJob` 的模型工厂参数。工厂默认缓存基座，示例显式传入 `cache_base=False`。下面展示只加载权重一次的用法，`optimizer`、`batch` 和 `evaluate` 使用自己的训练回调，接口见[完整示例](examples/repeat_qwen.py)。

```python
from forest_p.hf import QwenLoRAFactory, causal_lm_loss
from forest_p.training import TrainingJob

with QwenLoRAFactory(model_dir, cache_base=True) as factory:
    for seed in (737, 738):
        job = TrainingJob(factory, optimizer, batch, causal_lm_loss, steps=2,
                          seed=seed, batch_size=2, microbatch_size=1,
                          normalization="tokens", frozen_base=True, validate=evaluate)
        result = job.run(device="mps")
        print(seed, result.validation)
        del result
```

同一工厂仅用于进程内串行任务。返回的结果持有模型和优化器，需要导出时请先导出再释放。上下文结束会释放工厂自己的引用。切换权重或分词器时新建工厂。

### 用命令行微调并导出 Qwen 适配器

将 [qwen_job.py](examples/qwen_job.py) 复制到新目录。安装与当前 wheel 匹配的 `[lora]` 依赖。将环境变量 `FOREST_P_QWEN_DIR` 指向本机可信的未量化 Qwen2.5-0.5B 基座目录，其中需有配置、分词器和 safetensors 权重。示例不下载权重。下面在 macOS 使用 MPS，CPU 用户可将两处 `mps` 都改为 `cpu`。

```sh
export FOREST_P_QWEN_DIR="/path/to/Qwen2.5-0.5B"
forest-p train qwen_job.py --device mps --steps 2 --checkpoint-dir run --omit-frozen --require-check
forest-p resume qwen_job.py --steps 4 --checkpoint-dir run --omit-frozen --require-check --export-adapter adapter --output result.json
forest-p report result.json --verify-export adapter
python qwen_job.py adapter --device mps --receipt result.json
```

**检查重载结果。** 最后一步在新的进程中从本地基座和 PEFT 文件加载，不读取断点。输出应含 `passed` 为 `true`。脚本逐一核对 LoRA 权重，检查基座摘要、适配器摘要、验证目标数及验证损失差，容差为 0.0002。训练数据为八条短文本，验证用另外两条，仅用于核对微调机制。使用 FP32 AdamW，Q/V 秩 8。预训练基座和训练状态都要能放入设备内存。

`--omit-frozen` 只用于显式声明 `frozen_base=True` 的作业。它在断点中省去冻结参数，仍保存训练进度和优化器，重启时会检查本地基座。`--export-adapter` 只输出 `adapter_config.json` 与 `adapter_model.safetensors`，要求单个标准 Q/V LoRA 适配器，配置省略本机基础模型路径。可向 `PeftModel.from_pretrained` 显式传入匹配的基座和适配器路径。

### 用两台 Mac 分别交付适配器

用 [qwen_deliver.py](examples/qwen_deliver.py) 训练两个独立种子。M4 训练的结果会回传到控制端。每个种子输出一份 PEFT 配置、适配器权重和训练回执。直接分工用 `--mode split`。想在实际任务里积累记录时，用 `--mode learn --remaining 4` 明确允许尝试，并传入一致的历史目录。剩余批次包括本次。默认 `auto` 不会主动探索。

[准备环境、运行和重载](benchmarks/QWEN_COLD.md)给出了完整命令。`forest-p-0.5.0.dev51-qwen-delivery.zip` 附带两份短程训练样本和通用 wheel。用[本地推理示例](examples/use_qwen_delivery.py)指定原始 Qwen2.5-0.5B 基座和一个 `seed-N` 目录，即可在本机试用。适配器不能代替训练断点。已用全新基础环境安装补充包中的 wheel 并复算记录。用本机已有的 LoRA 环境在 CPU 上重载两份样本，验证损失与原 MPS 结果的最大差约为 0.00013041，低于 0.0002。用种子 95402 的交付目录完成了 12 个词元的贪心生成。

### Qwen 联合训练和恢复

**在原控制机复用旧断点。** 对已结束、无 SSH 监督标记的双机对照，使用[本地 Qwen 恢复配方](benchmarks/RESUME_ROOT.md)。以下三种 SSH 场景仍需匹配的 dev52 环境。保留原监督日志，不要删除标记或复制待核对的断点来绕开观察步骤。

**希望在 SSH 训练连接中断后自动接管。** dev52 的[双 Mac 执行示例](examples/qwen_ssh.py)支持显式启用 `--takeover-on-disconnect --observer-socket "$WATCH"`。两条 SSH 主连接必须独立。控制端确认训练连接消失、两端旧进程组退出并找到完整断点后，允许原 M5 单机接管一次。观察状态不明时停止。详见[环境准备、恢复命令和故障对照](benchmarks/QWEN_SSH.md)。通用命令行不会自动执行这个操作。

**训练和观察连接都断开了。** 使用当前源码或 `forest-p-0.5.0.dev52-qwen-reconnect.zip` 启动的受监督作业，退出码 `3`、状态 `observation_pending` 表示尚不能安全接管。保留原检查点目录、隐藏文件和失败输出。重新连接原辅助机后，按[操作指南](benchmarks/QWEN_RECONNECT.md#继续自己的任务)指定新的 `--observer-socket`，选择 `--resume` 恢复双机或 `--resume --single` 由原控制机继续。原辅助机仍不可达时，不要绕过检查。此功能在示例控制器中，旧版 dev52 压缩包需要另取补充脚本。

**原辅助机暂时连不上，又需要尽快得到结果。** 新版[独立续训入口](examples/qwen_offline.py)在显式确认远端状态未知后，锁住原任务和本地写入目录，在全新目录独立复制已提交的断点并由 M5 完成训练。原日志仍为 `pending`。旧任务可能仍在计算，后续需自行选择使用哪份结果。该功能只适用于受监督的双 Mac Qwen 示例，详见[适用条件、命令和三组实测](benchmarks/QWEN_ISOLATED.md)。可使用本轮源码或 `forest-p-0.5.0.dev52-qwen-isolated.zip`，原版 dev52 wheel 保持不变。

**手动恢复 dev51 创建的双机任务。** 使用[双 Mac 恢复示例](examples/qwen_recover.py)时，保留控制端的检查点目录，确认原进程已退出，换一个输出目录。同一对 Mac 继续时加 `--resume`。只用原 M5 接管时加 `--resume --single --allow-shrink`。程序每 8 步存盘，重启后从最近的完整断点继续。原始基座和训练断点都要保留。

[实机结果与复现步骤](benchmarks/QWEN_LINK.md)覆盖三个种子。训练连接中断后，双机从第 16 步继续到 32 步，结果与未中断训练逐步一致。M5 单机接管的最大验证损失差为 1.63 × 10⁻⁷。可在启动时选择 `--stop-on-peer-failure`，让示例在辅助进程明确报错后提前退出，实测退出等待中位数从 45.40 秒降至 6.70 秒。SSH 控制连接始终可用。此选项默认关闭，恢复需手动启动。

如果有两台 Mac，请先看[双机准备、预检及六组交错对照](benchmarks/QWEN_MACS.md)。[执行器](benchmarks/run_qwen_macs.py)复用已认证的 SSH 连接，先验证两端环境，再分别测两台单机和联合训练。使用本轮源码或补充包，可用 `python -BS benchmarks/check_qwen_macs.py --check-sources` 离线复核 18 份脱敏记录。原始验收用节点 0 内部计时，双机比最快单机多用 41.43%（中位数），未达到节省 10% 的目标。

`benchmarks/qwen_cluster.py` 支持离线 Qwen2 / Qwen2.5 Q/V LoRA。以下例子先在本机用 M5 和 CPU 跑两步，再由原 M5 继续到总共四步并导出适配器。使用新的输出目录和可信的本地检查点目录。单独执行第二行训练命令前，需要第一行已经提交检查点。

```sh
MODEL=/path/to/Qwen2.5-0.5B
python benchmarks/qwen_cluster.py --model-dir "$MODEL" --mode local-pair --devices mps cpu \
  --steps 2 --checkpoint-dir .training/qwen-job --checkpoint-interval 2 --output .training/qwen-first.json
python benchmarks/qwen_cluster.py --model-dir "$MODEL" --mode single --devices mps \
  --steps 4 --checkpoint-dir .training/qwen-job --checkpoint-interval 2 --resume --allow-shrink \
  --save-adapter .training/qwen-export --output .training/qwen-restored.json
```

如果原辅助设备仍在，第二次沿用 `--mode local-pair --devices mps cpu` 并去掉 `--allow-shrink`。物理双机要换用新会合前缀，双方保持相同检查点选项，仅协调机读写快照和导出目录。不可改换根节点、调换成员或临时扩容。恢复前核对分词结果、初始配置和冻结基座，保留已提交步骤的分片记录。进程中断时只需从最新完整快照重启。

在自己的脚本中可用 `from forest_p.hf import export_qv_adapter`，训练结束后仅在 rank 0 调用 `export_qv_adapter(result.model, output_dir)`。支持由 `qv_lora` 创建的单个默认适配器。它校验导出的配置和张量后发布到新目录，保留现有目录。加载适配器仍需同一基座，续训使用训练检查点。

本机已测试辅助进程在第 16 步提交后退出。恢复双设备到 32 步时训练状态与连续参考一致。改用原 M5 单独完成时，最终适配器摘要变化，验证损失差为 8.02×10⁻⁶。再次启动已完成的任务未重复更新。见[恢复实测与完整命令](benchmarks/QWEN_VALIDATION.md)。

### 断点恢复

**控制写盘频率。** `forest-p train train.py --device cpu --checkpoint-dir run --checkpoint-interval 3` 在全局第 3、6、9… 步和结束时各写一次，重合只写一次。默认间隔 1。已完成的目标再次恢复不会重复提交。恢复时可以更换间隔，断点身份保持不变，计时历史分开。间隔越长，故障时可能需要重算的批次越多。

**确认实际恢复位置。** `forest-p plan train.py --resume --checkpoint-dir run --checkpoint-interval 3` 显示 `checkpoint_plan`、`checkpoint_cursor_hint` 和 `checkpoint_skipped_hint`。训练进程取写入锁后重新核对，以正式结果或 `forest-p report` 给出的 `resumed_from_step` 和 `checkpoint_summary` 为准。摘要包含本次实际提交次数与跳过的代数。原因分为 `integrity`（文件类型或摘要不符）、`nonfinite`（非有限参数或优化器值）和 `cast_overflow`（加载时优化器精度转换溢出）。拓扑、配置、历史分片或非持久缓冲不一致会终止恢复，避免误用另一任务的旧状态。

**同一任务只允许一个写入者。** dev52 的 `TrainingJob` 在读取或提交检查点前为本地任务目录加锁，持有到验证和训练清理结束。并发启动相同目录和 `workload` 的任务会收到 `Checkpoint writer already active`。先确认原任务已经结束，再恢复。不同 `workload` 的任务可以并行。不要删除或替换正在使用的目录。旧版本不会遵守这把锁，网络文件系统和 Windows 实机尚未验证。若子进程继承了锁，异常退出后需等持有该锁的进程全部结束。

给 `TrainingJob` 传入 `checkpoints=Checkpoints(".training/checkpoints", workload="data-v1-model-v1", interval=10)`。`Checkpoints` 从 `forest_p.training` 导入。重启时设置 `resume=True`，保留同一工作负载标识和拓扑，使用新会合前缀。`steps` 是包含已提交批次在内的总目标步数。可选的 `scheduler_factory(optimizer)` 只在真正更新参数后推进无参数的 `scheduler.step()`。

在新目录中，先保存第 2 步，再接着跑到第 5 步。第二次输出的 `resumed_from_step` 应为 2。

```sh
python examples/train_transformer.py --device cpu --steps 2 --checkpoint-dir .training/copy
python examples/train_transformer.py --device cpu --steps 5 --checkpoint-dir .training/copy --resume
```

安装 `forest-p[hf]` 后，用同一入口验证 GPT-2 的下一词元预测。请使用两个独立的新目录。后两条命令的最终损失和验证损失应一致，`valid_tokens` 均为 8128。每步 16 条序列，每条长度 128，移位后计入 127 个目标。

```sh
python examples/train_transformer.py --model gpt2 --device cpu --seed 55940 --steps 2 --checkpoint-dir .training/gpt2-split
python examples/train_transformer.py --model gpt2 --device cpu --seed 55940 --steps 4 --checkpoint-dir .training/gpt2-split --resume
python examples/train_transformer.py --model gpt2 --device cpu --seed 55940 --steps 4 --checkpoint-dir .training/gpt2-full
```

**单机自动选择时如何恢复**　从 dev27 起，直接传入 `AutoDevices(job.probe, steps=job.steps, workload=...)` 时，单机同拓扑续训会先检查保存的主机和设备，沿用原分组。试跑、CPU 负载判断和缓存推荐都不能切换这次恢复的设备。示例使用新的目录。

```sh
python -B examples/train_transformer.py --cluster --steps 8 --probe-budget-seconds 0 \
  --checkpoint-dir .training/copy-resume --history-dir .training/resume-history
python -B examples/train_transformer.py --cluster --steps 12 --resume \
  --checkpoint-dir .training/copy-resume --history-dir .training/resume-history
```

第二次应返回 `selection=checkpoint`、`probe_steps=0`、`completed_steps=4`。再执行一次第二条命令，新增步数为 0。两次都跳过完整计时写入。这里的新增步数按实际处理的批次统计。存在空掩码时，优化器更新次数可能更少。

恢复前额外读取一次受信任的快照，检查摘要与数值。预读的游标仅作为提示，工作进程还会校验实际加载的状态。设备缺失、主机不同、存档与主加速器要求冲突时会报错。自定义探针包装、物理多机与缩机恢复请显式指定设备并核对拓扑。已有的显式分组不受自动路由干预。

在同时有 CPU 和加速器的机器上，运行 [设备冲突与跨步数恢复验收](benchmarks/validate_resume_selection.py) 可检查当缓存推荐其他设备时的续训结果。脚本在临时目录中故意触发一次重复写入检查点的错误。最终应输出 `"passed": true`。

```sh
python -B benchmarks/validate_resume_selection.py
```

标识应覆盖数据顺序、模型配置、优化器和调度器。每个标识只用一个写入者。多参与者须设 `dynamic=False`，默认保持设备、主机和微批配置一致。rank 0 使用支持原子硬链接的可信目录。每个已提交版本默认包含完整模型、优化器、随机状态和训练进度，保留旧版本。设置 `omit_frozen=True` 须同时开启 `frozen_base=True`，恢复时校验本地基座。快照会检查权重共享关系、参数和优化器状态。文件损坏或数值溢出时尝试上一份完整快照。配置不兼容会报错。试跑不读写检查点。

## 目录结构

```text
forest-p/
├── python/forest_p/  Python 训练包
│   ├── nn.py         PyTorch 算子接入
│   ├── training.py   通用训练任务与恢复
│   ├── hf.py         Transformers 损失与 PEFT 入口
│   ├── elastic.py    可选主机登记
│   ├── experiments.py  多实验规划和执行
│   ├── cluster.py    节点配置、会合与设备登记
│   └── hybrid.py     样本动态派发、梯度归并与权重同步
├── csrc/             CUDA 算子与原生编解码扩展
├── DEVICE_SELECTION.md  试跑预算、设备历史与故障处理
├── EXPERIMENT_GUIDE.md  多实验调度与复用
├── benchmarks/       训练示例与性能对照
├── src/              Rust CPU／Metal 作业执行器
├── cluster/          Rust 多节点执行与 gRPC 协议
├── examples/         Rust 示例与 Python 集群配置
│   └── cluster.json  单节点和多节点共用的配置模板
├── assets/readme/    架构图与算法图
├── pyproject.toml    Python 包配置
├── setup.py          可选原生扩展构建
└── Cargo.toml        Rust 实现的构建配置
```

## 架构一览

![系统架构图。启动探测后，单设备执行在线算子选路，异构集群动态分片并同步训练](assets/readme/architecture.png)

| 计算路径 | 算子实现 | 已验证环境 |
| --- | --- | --- |
| Apple MPS / Metal | 残差 RMSNorm。M5 特化覆盖前馈、注意力、QKV 反向、RMSNorm 与词嵌入 | macOS M5 单卡、编译训练和同机 CPU＋GPU |
| NVIDIA CUDA | 原生 CUDA PyTorch。可选扩展提供融合残差 RMSNorm | Windows 11＋RTX 4080 单卡 FP32／BF16 |
| CPU | 原生 PyTorch 算子，可参与异构训练 | macOS 与 Ubuntu x86-64 |

`forest_p.device` 返回自动选择的设备，`forest_p.environment` 提供探测结果。已经放置的张量在原设备执行，不满足融合条件时回退到原生实现。标准数据并行可走独立的 `distributed_session`（DDP／NCCL 或 Gloo）。仓库中的 Rust 矩阵与向量执行器单独构建。

## 算法设计

### 在线算子编排

![在线算子编排。候选至少赢三对，配对耗时比的中位数不超过 0.98，且配对总耗时更短时改选。复用选路后根据负载变化复评](assets/readme/operator-routing.png)

一轮常规试探最多四对。图中 `a_j` 为当前实现耗时，`b_j` 为候选耗时，三项同时成立时改选。

单设备 eager 可复用相近序列长度的实测结果。`training_report(optimizer)` 查看选路记录，`nn.compile_training` 支持符合条件的 M5 BF16 前馈图内选路。

遇到 TorchDynamo 图中断时，M5 BF16 前馈会走普通编译路径，并在后续前向重新尝试全图捕获。重试间隔最多为 32 次优化器更新，或在 1 秒后到期，以先达到的条件为准。发生回退的更新会跳过选路计时。[编译选路实现](python/forest_p/_compiled_ffn.py)

### 异构派发与梯度归并

![异构训练时序图。各设备按分片计算，主机代表汇总梯度，rank 0 按样本数加权归并并更新模型。图含最迟梯度到达时间目标和全局梯度公式](assets/readme/hybrid-training.png)

设备速率 `r_i` 由实测样本数除以前反向时间并平滑得到。常规分配按速率比例和最大余数取整。上行感知调度寻找能缩短最迟梯度到达时间的分片方案。

图中 `B` 是全局批量，`d_{h(i)}` 是设备所在主机组的上行延迟，`ℓ_i` 是分片下限。各设备返回分片平均梯度 `g_i`，以样本数 `n_i` 加权。

默认的 `trainer.step` 适合每条样本等权的损失。变长或带掩码的语言模型可以显式选择按有效 token 平均。所有 rank 使用同一种模式，回调按每个微批返回标量损失总和与有效目标数。

```python
import torch.nn.functional as F

def token_loss(start, stop):
    labels = targets[start:stop].reshape(-1)
    logits = model(inputs[start:stop])
    loss_sum = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels,
                               ignore_index=-100, reduction="sum")
    return loss_sum, (labels != -100).sum()

record = trainer.step(len(inputs), token_loss, microbatch_size=8, normalization="tokens")
```

示例假定输入和标签已放到本地设备。分片仍按样本分配，损失和梯度按全局有效 token 数归一化。全局都是掩码时，`valid_tokens=0`、`loss=None`，会记录本批并同步缓冲区，跳过优化器更新。外部学习率调度器也应跳过本次更新。首批按样本校准在此模式下停用。

两种模式都会在归并梯度并转为参数精度后检查有限性。遇到 NaN 或 Inf 时，所有 rank 报错，优化器和已提交步数保持不变。该会话随即终止，恢复时从已知正常的检查点以新前缀重启。前向已写入的缓冲区和数据游标不会自动回滚。

请在两个 `trainer.step` 之间切换参数冻结状态。微批累积期间，`requires_grad_(False)` 会保留之前的梯度。训练器发现冻结参数仍带梯度时会拒绝本次更新，以免优化器使用未经归并的梯度。

### 集群通信

![集群通信流程图。按能力和实测成本选用原始 FP32 帧或无损压缩与差分，接收端校验、应用并回执](assets/readme/cluster-transport.png)

图示为协商通过的分组路径。TCPStore 承载跨机交换。权重差分基于已确认帧，周期性发送原始帧以刷新估计。作业也可显式启用 BF16 梯度或带误差反馈的 INT8 权重，具体取决于各进程的能力。

### 作业恢复与训练报告

Rust 集群在有并发上限的后台任务中准备作业、编码分片和读取已签名的检查点。`forest-submit` 的 `--status` 只读取已发布的状态，`--explain` 为整份图报告复用同一份工作节点探测结果。若在入场期间取消作业，调度器先恢复检查点，再持久化租约撤销。[图状态查询](cluster/src/graph.rs) · [调度器](cluster/src/scheduler.rs)

分布式训练在写入检查点前拒绝非有限验证损失，并在进入 ZeRO-2 初始化前协调各进程的 DeepSpeed 可用性检查。单机对照按配置记录失败，保留其他已完成的结果，并以原子方式发布 JSON 报告。[分布式训练](benchmarks/distributed_train.py) · [单机对照](benchmarks/train.py)

## 快速开始

### 安装与准备

从源码根目录安装。基础包需要 Python 3.10+，可用 `python -m pip install .` 独立安装并查看设备报告。以下单节点和多节点示例使用支持 `torch.distributed` 的 PyTorch 2.7+。NVIDIA 训练需要兼容的驱动和 CUDA 版 PyTorch，构建可选内核时才需要匹配的 CUDA Toolkit 与编译器。

已取得本地 wheel 时，可用 `python -m pip install "./forest_p-0.5.0.dev54-py3-none-any.whl[torch]"`，需要微调时将 `torch` 换成 `lora`，需要运行标准 DDP 对照时换成 `ddp`。可选原生编解码 wheel 仅用于匹配的 Apple Silicon 与 CPython 3.13 环境。自行构建该变体时从解压后的源码目录构建，扩展版使用独立的本地版本号。

设置 `SOURCE_DATE_EPOCH` 后，构建源码包时会统一归档时间、目录和文件权限并清除归档成员的本机账号信息。默认未设置时仍由 setuptools 打包。本机两次构建使用相同源码、CPython 3.13.14、setuptools 84.2.1 和相同压缩工具链，逐字节核对了源码包与两种 wheel。解压后再次打包会改变 setuptools 生成的清单，不能据此推断跨工具链或重打包时也得到相同字节。

在 macOS 为分发构建时，请设置固定的 `SOURCE_DATE_EPOCH`。这会关闭两个编解码扩展的调试信息，避免把构建者的本地用户路径带入 wheel。下列命令在已解压的源码目录执行，数字为本轮使用的时间戳。构建后用实际文件名运行 `python -B -S benchmarks/check_wheel.py 文件路径`，核对模块、依赖和扩展。

```sh
SOURCE_DATE_EPOCH=1798156800 FOREST_P_BUILD_RICE=1 FOREST_P_BUILD_EXACT_GRADIENT=1 \
  python -m pip wheel . --no-deps --wheel-dir dist
```

```sh
python -m pip install ".[torch]"
python -m forest_p
```

安装后可在解压目录运行 `python benchmarks/check_installation.py`，检查当前解释器找到的包和源码是否相符，并离线复算随包的训练记录。加 `--wheel 文件路径` 还可以对照指定 wheel 中的文件。自检无需下载模型或启动训练。复算成功只说明归档与当前实现一致，实际训练效果取决于本机。

要在新机器上实际训练并验证恢复，在安装了 `.[torch]` 或 `.[hf]` 的环境运行[单机验收脚本](benchmarks/validate_platform.py)。选择本机可用的一个设备。脚本不会下载权重，输出文件须使用新名称。

```sh
python benchmarks/validate_platform.py --device cpu --wheel ../forest_p-0.5.0.dev54-py3-none-any.whl --hf bert --output cpu-receipt.json
python benchmarks/validate_platform.py --device mps --wheel ../forest_p-0.5.0.dev54-py3-none-any.whl --hf bert --output mps-receipt.json
python benchmarks/validate_platform.py --device cuda:0 --wheel ../forest_p-0.5.0.dev54-py3-none-any.whl --hf bert --output cuda-receipt.json
```

上述示例假设已安装指定的通用 wheel。只核对当前安装和运行时可省略 `--wheel`，这时回执不能用于下方的同包比对。若使用带扩展的 wheel，请换成实际安装文件。脚本先在独立子进程检查 CUDA，再开始训练。失败时查看回执的 `stage` 和 `error`。

| `cuda_preflight` 错误 | 先检查什么 |
| --- | --- |
| `torch_import_failed` / `torch_no_cuda` | 当前解释器能否导入 PyTorch、安装的 PyTorch 是否包含 CUDA |
| `cuda_unavailable` | NVIDIA 驱动、设备可见性及运行环境的 GPU 权限 |
| `cuda_index_out_of_range` | 可见设备数量与传入的逻辑编号，编号从 0 开始 |
| `cuda_extension_not_loaded` / `cuda_extension_unsupported` | 显式指定的 CUDA wheel 能否加载扩展、是否覆盖该卡的计算能力 |

通用 wheel 可走 PyTorch 路径，`device_supported` 只描述可选扩展。预检没有执行融合算子。当前版本尚未在 CUDA 实机上验收。

在 `checkpoint_preflight` 阶段，验收脚本会用临时小文件测试正式检查点所需的路径深度、写入、同步、硬链接、同名拒绝、读回和清理。若遇到 `checkpoint_path_too_long`，可用 `--work-dir` 指向已有的短路径目录。若遇到 `checkpoint_hardlink_failed`，请检查目标文件系统的硬链接支持和权限。报告目录也需要支持硬链接。该检查不估算大模型所需磁盘空间。

各子进程核对包路径和版本。脚本比较原生 Transformer 的 CPU 参考、目标设备连续 5 步、从第 2 步恢复至第 5 步的末步训练损失和验证损失，绝对容差均为 0.0002。另核对第 2、4、5 步的文件摘要及从第 2 步到第 5 步的验证改善。只从第 2 步实际恢复。可选的 BERT 小配置仅验证能否训练两步和有效标签计数。未安装 Transformers 时在 `hf.status` 中标为跳过。结果只写本机，未收集权重和账号路径。

#### 核对来自不同机器的回执

在每台机器上安装**同一个通用 wheel**，运行上述验收命令时都传 `--wheel` 指向该文件。将回执放到同一目录后，在匹配的源码根目录用标准库复核。以下示例要求 macOS 上 CPU 和 MPS 都实际完成 BERT 小配置测试。

```sh
python -B -S benchmarks/check_platform_receipts.py \
  --wheel ../forest_p-0.5.0.dev54-py3-none-any.whl --require darwin/cpu --require darwin/mps \
  --hf bert cpu-receipt.json mps-receipt.json
```

可用 `--require linux/cuda` 或 `--require win32/cuda` 指定其他目标。不指定时，只检查提交的操作系统与设备组合。`--hf` 要求每个指定组合至少有一次该模型通过，跳过不算通过。退出码 0 表示符合要求，1 表示有缺项，2 表示回执、包或参数不合格。不同平台的原生扩展 wheel 请分别核对。

工具按 wheel 摘要检查安装信息、设备、优化器步数和断点进度，并重算训练与验证损失差。它只能检查已提交记录的一致性，无法证明机器身份、独立用户数量或实际跨机训练能力。

#### 准备 TinyDecoder 语料

运行 TinyDecoder 基准前，在单节点主机或多节点的节点 0 准备示例语料。原生 Transformer 和小配置 Transformers 示例不需要这一步。

```sh
python benchmarks/train.py prepare --data .training/tiny-shakespeare.txt
```

### 单节点

`examples/cluster.json` 的 `nodes` 默认只有一个条目，启动器会在本机登记 CPU 和 PyTorch 可用的 GPU。

```sh
python benchmarks/hybrid_decoder_scaling.py --config examples/cluster.json
```

只验证自动选择的单个设备时，可运行 `python benchmarks/train.py smoke --data .training/tiny-shakespeare.txt`。

单机 DDP 基准请安装 `.[ddp]`。它包含 PyTorch 和 NumPy，在本轮环境中，PyTorch 通过 NumPy 还原工作进程间传递的 Python 对象。仅用 `.[torch]` 可运行原生 Transformer 和异构训练示例。

若 `torchrun` 长时间停在工作进程启动前，可使用 `--launcher file`，让两个本机进程通过共享文件会合。实测环境中 PyTorch 在记录启动事件时等待主机名解析，显式指定回环地址仍会触发查询。以下命令使用已准备好的 Tiny Shakespeare 语料，三步只检查训练和验证能否运行。

```sh
python -m pip install ".[ddp]"
python -m benchmarks.compare_distributed --launcher file --device cpu --nproc 2 \
  --global-batch 4 --steps 3 --pairs 1 --precision fp32 \
  --data .training/tiny-shakespeare.txt --output .training/ddp-local
```

### 启动前预览设备和成本

在同一台机器上，可以先让选择器解释这次训练会怎么启动。下面的命令只读取本机设备和可用记录，不启动训练进程，不调用模型试跑，也不保存缓存或训练历史。

```sh
python examples/train_transformer.py --cluster --steps 384 --preview-devices \
  --history-dir .training/copy-history --cache-dir .training/copy-cache \
  --expected-runs 3 --probe-payback eligible
```

去掉 `--preview-devices` 即可正式运行。若只关心这一次，改用 `--expected-runs 1`。TinyDecoder 也支持该选项，需组合 `--mode cluster --device-policy auto`，缓存参数名为 `--selection-cache`。在自己的脚本中，用同一份 `AutoDevices` 配置预览。主机、线程预算与 Store 类型要与实际启动相同。

```python
from forest_p.cluster import preview_devices

report = preview_devices(policy)  # policy 也是 launch 的 device_selection 参数
print(report["source"], report["estimate"])
```

| 想确认的问题 | 查看 JSON 中的字段 |
| --- | --- |
| 已经选好设备了吗 | `source=pending` 表示需要试跑，`selected_ranks` 为空值。`fallback_ranks` 给出跳过试跑时的备选。已选定时按 `roster` 查原始设备编号 |
| 预计会多花多少时间 | `estimate.planned_probe_cost_seconds` 是这次计划支付的试跑成本。跳过时为 0。没有计时依据时可能为 `null`。`probe_cost_seconds` 保留可用的假设试跑成本 |
| 正式运行还要付哪些成本 | `estimate.candidates` 列出候选组的启动和退出、根节点、训练和预测总秒数。各分项独立取中位数。预测不含本次试跑，也未覆盖进程导入、最终验证和报告的全部成本 |
| 预计能省回来吗 | `estimate.minimum_runs` 是按当前估计首次严格超过试跑成本的次数，恰好打平仍跳过。`net_saving_seconds` 按可复用次数计算。缺少依据或没有正收益时不提供回本次数 |

第一次运行通常只有步数判断。单一可用设备、有效断点或命中缓存时可以直接启动。预览只反映当时的状态，读取断点或采样 CPU 负载也需要时间。实际启动会重新检查。独立运行一次预览还要支付 Python 和 PyTorch 启动时间，无需在每次训练前都执行。

**何时选择 `eligible`**　有同类任务的完整计时，又担心微小优势无法通过正式评分时，可以试用此项。它按本次预计步数逐次重算历史候选。只有当一组设备在当次评分中获选，才计入它相对免试跑路径的预计节省，落选时按零计。对每个固定组合分别取中位数，再看其中最佳值能否抵消试跑成本。该规则只能让原本可能进行的试跑提前跳过，未改变试跑后的评分、缓存命中或手动指定的设备。

[两组 384 步实测](benchmarks/PREVIEW.md)均由零预算最快。相对同组更快的手动方案，带两条历史的默认策略耗时差距中位数为 +6.05%，最差 +11.26%。`eligible` 为 +1.03% 和 +2.34%。若另跑一次预览，`eligible` 为 +5.20% 和 +6.67%。两组中 `median` 和 `eligible` 做出了相同选择。单次任务建议先用空缓存和 `--probe-budget-seconds 0` 留下对照。

### 查看正式训练的选择和实耗

如果训练已经要启动，可以加 `--explain-selection`，无须另外运行预览。下面用原生 Transformer 和一个新缓存目录演示现场测量与复用。需要一台可用的加速器和 CPU。第一条会付出试跑成本，两条都会完成训练。

```sh
python -B examples/train_transformer.py --cluster --steps 24 --accelerator-primary \
  --cache-dir .training/explain-cache --calibrate --explain-selection
python -B examples/train_transformer.py --cluster --steps 24 --accelerator-primary \
  --cache-dir .training/explain-cache --probe-budget-seconds 0 --explain-selection
```

查看输出的 `selection_explanation`。先用 `selected_ranks` 和 `source` 核对入选设备及决策来源，再比较 `actual.training_seconds` 和 `actual.other_seconds`。后者还包括验证和等待。实际选择费用 `selection_seconds` 单列。各段不覆盖整个命令，比较总用时请同时计入解释器启动、输出和退出。

在自己的脚本中使用 `AutoDevices(..., explain_selection=True)`，从节点 0 的 `launch(...)` 返回值读取 `membership.selection["explanation"]`。使用 TinyDecoder 时加上 `--mode cluster --device-policy auto --explain-selection`，读取报告中的 `device_selection.explanation`。详见[字段和计时边界](DEVICE_SELECTION.md#正式训练解释)与[同次预测和实耗](benchmarks/EXPLAINED_SELECTION.md)。

**实测提醒。** 四组 256 步任务中，复用和零预算每次都选中单 M5，训练总用时仍相差 5.39 秒，其中选择费用只相差 0.005 秒。比较多组端到端时间才能判断是否值得启用。这 22 次计时来自 dev34 候选包。详见[各项费用的计时范围](DEVICE_SELECTION.md#正式训练解释)。

### 数据在另一台主机上时

如果数据不能离开节点 0，请在 `AutoDevices` 中指定 `root_node=0`。如果各台机器都能获取数据，可以传入 `root_costs_seconds=(0.0, 8.0)`。这表示节点 1 成为根节点时，每次还有 8 秒没有包含在训练计时里的搬运费用。实际的数据准备仍由应用完成。

dev35 修复了正式历史推荐漏算这笔费用的问题。假设两个节点完成训练分别需要 14 秒和 10 秒，计入搬运后分别需要 14 秒和 18 秒，选择器会保留节点 0。把额外费用改成 1 秒，节点 1 就更快。原始训练记录仍保留 14 秒和 10 秒。

已安装 `[torch]` 的环境可以用两个逻辑 CPU 主机复测。下面的命令在新建的临时目录执行六次四步训练，输出路径需尚未使用。

```sh
OMP_NUM_THREADS=1 python -B benchmarks/validate_root_costs.py --output root-costs.json
```

[配置和计时说明](benchmarks/ROOT_COSTS.md)列出三组预设的历史耗时与费用。验证只检查调度与更新结果，尚未测量物理网络中的数据搬运时间。

### 直接复用历史校准

已有同配置的完整校准，希望这次不再试跑时，用下面的命令查看是否能直接选定设备。这里使用历史目录，不带原始缓存目录，避免一次缓存命中遮盖多次校准的结果。

```sh
python -B examples/train_transformer.py --cluster --steps 512 --accelerator-primary \
  --history-dir .training/copy-history --reuse-calibrations --probe-budget-seconds 0 \
  --max-age-seconds 3600 --preview-devices
```

`source=profiles` 表示已采纳多份历史计时，`source=budget` 表示按预算直接启动。两者都可能使用同一个加速器。用 `plan.profile_reuse.reason` 核对原因，`estimate.profile_count` 和 `estimate.candidates` 给出参与判断的记录数和候选耗时。零预算下预览与实际选择现已共用同一套读取逻辑。没有历史、历史过期或多份计时意见不同，都可能触发回退。预览不会锁定后续的正式选择。

去掉 `--preview-devices` 启动训练。`--max-age-seconds` 设置可用记录的有效期，默认一小时。请沿用采集时的设备、候选限制和试跑步数。详见[采集与失效示例](DEVICE_SELECTION.md#直接复用与有效期)和[同入口五路实测](benchmarks/DIRECT_REUSE.md)。

**日常训练可以直接启动。** 在 M5 上对照的四组 128 或 512 步任务中，两组校准意见不同，另两组预测用时波动过大。四次都回退到单 M5。单独预览会再次启动 Python，适合第一次检查配置或排查选择原因。需要知道训练实际用了哪些设备时，以正式作业的选择记录为准。

### 在本机快速比较单设备

当模型在每个设备上都能独立训练，且不需要联合分批时，可以让启动器逐个试跑本机设备。以下示例使用原生 PyTorch Transformer。首次运行请给缓存和历史指定新目录。第二条命令用新种子，禁止付费试跑。

```sh
python examples/train_transformer.py --cluster --local-single-trials --steps 512 --seed 55812 --probe-budget-seconds 1 --cache-dir .training/local-cache --history-dir .training/local-history --trace-startup
python examples/train_transformer.py --cluster --local-single-trials --steps 512 --seed 55818 --probe-budget-seconds 0 --cache-dir .training/local-cache --history-dir .training/local-history --trace-startup
```

看 `selection` 确认实际路径。`measured` 表示已完成试跑，`cache` 表示命中缓存，`history` 表示采用正式训练实耗，`budget` 表示按预算回退。若第一条只完成部分候选，第二条可能没有缓存可用。1 秒为软上限，当前试跑可以超时完成。零预算不会启动新试跑，缺少证据时仍可能选中较慢设备。

配置了正式训练历史时，如果历史库暂时不可读，本次会跳过旧缓存。连续两次按历史推荐运行都显著慢于另一组独立对照时，选择器也会放弃旧依据。可查看[重新采集的条件](DEVICE_SELECTION.md#让手动运行成为正式历史)。

dev38 [开发期的 192 步检查](benchmarks/LOCAL_TRIALS.md)中，两个独立进程试跑加正式训练共用 3.66 秒，同进程比较共用 1.86 秒，直接指定 CPU 用 1.63 秒。交付包顶层 README 保留了 dev38 的交错复测。需要联合训练或进程隔离时保留默认模式。使用自定义脚本前请查看[试跑的适用条件和历史共享规则](DEVICE_SELECTION.md#同进程试跑的适用条件)。

### 按时间目标提前结束试跑

有些训练只要能及时完成，就可以省掉第二次试跑。下面两条命令各设两个时间。`--probe-budget-seconds` 控制试跑开销，`--selection-target-seconds` 设定预计完成时间。两者都是软限制。第一条用原生 Transformer，优先试 CPU。第二条用 `forest-p[hf]` 自带接口构建随机初始化的 GPT-2，在有 MPS 的 Mac 上按登记顺序先试 MPS，无需下载权重。

```sh
python examples/train_transformer.py --cluster --local-single-trials --local-trial-order cpu_first --selection-target-seconds 2 --target-include-startup --probe-budget-seconds 1 --steps 192 --trace-startup
python examples/train_transformer.py --model gpt2 --cluster --local-single-trials --selection-target-seconds 8.5 --target-include-startup --probe-budget-seconds 1 --steps 192 --trace-startup
```

- `--target-include-startup` 从脚本入口开始计时，包含框架导入、准备、选择与正式执行。不含解释器进入脚本之前和回调完成后的进程退出时间。省略后从选择开始计时。
- `selection=target` 表示提前采纳一个设备。查看 `selection_explanation.target.checks`、`actual_seconds` 和 `within_target`。`measured` 表示完成了整个比较，`budget` 表示回退。部分试跑不会生成完整校准缓存。
- 两个任务的起始设备和目标参照[先前的本机结果](benchmarks/TRIAL_ORDER.md)设置。换模型、批量、设备或网络后请用你自己的时间目标。只关心哪台设备更快时，省略目标并给足试跑预算。

**重复执行同一训练时**，可以加 `--history-dir .training/local-budget --local-budget-history`，同时开启 `--guard-probe-budget`。两次同设备、同步数的可比正式执行之后，历史实耗可以阻止过于乐观的提前接受。若已测得某设备的试跑用时，也能用 `--local-probe-reserve mps=0.20` 为它预留 0.20 秒。各选项和适用范围见[按设备核算试跑和启动时间](DEVICE_SELECTION.md#按设备核算试跑和启动时间)。

### 试跑预算只够一台或为零

先看是否有可复用的独立记录。dev41 的[76 次实机对照](benchmarks/LOCAL_FALLBACK.md)中，两种模型用已有记录都选到了较快设备。若为选择设备专门补做手动训练，两类任务都未收回成本。以下选项保留固定设备、断点恢复和已有可靠结论的优先级。

| 手上的信息 | 建议 | 如何核对 |
| --- | --- | --- |
| 只有两台合格设备，有可接受的完成时间 | 用 `challenge` 试回退设备之外的一台。加 `--guard-challenge-target` 在试跑前检查剩余时间 | 看 `selection_target.precheck`、`checks` 和 `selection_reason` |
| 不想花时间试跑，已有同样步数的手动记录 | 零预算加 `--local-fallback auto`。每台合格设备至少两次，最近两次都要有明确优势 | `local_fallback.reason=manual_controls` 表示使用了这组记录 |
| 两台设备都测过，但有一次特别慢 | 用 [`--local-fallback interval`](#用已有手动记录选择设备) 检查用时区间 | 查看 `min_seconds`、`max_seconds` 和 `local_fallback.reason` |
| 没有可比记录，已有设备偏好 | 把 `auto` 换成 `cpu`、`mps` 或 `cuda:0`。偏好仅在设备可用、没有相反证据时生效 | `device_hint` 表示采用偏好。需要强制选择时用 `--fixed-device` |

在源码目录运行，示例假设有两台合格设备。第一条的目标从脚本入口计时，第二条不会启动新试跑。没有可比记录时，`auto` 保留原回退顺序。若已有手动对照，请沿用相同的历史目录、步数和计时配置。

```sh
python examples/train_transformer.py --cluster --local-single-trials --local-trial-order challenge --guard-challenge-target --selection-target-seconds 2.652 --target-include-startup --probe-budget-seconds 0.30 --steps 192 --trace-startup
python examples/train_transformer.py --cluster --local-single-trials --local-fallback auto --probe-budget-seconds 0 --history-dir .training/local --steps 192 --trace-startup
```

**目标已经过期也会继续正式训练。** dev41 实测有一次 GPT-2 启动用了 3.269 秒，目标仅 2.652 秒，随后仍做了 CPU 试跑。dev42 开启预检时遇到这种情况会立即采用回退设备。已在执行的试跑仍可能超过软预算。没有足够信息时，预检不会猜测新模型的速度。详见[预检顺序和报告字段](DEVICE_SELECTION.md#试跑前还剩多少时间)。

### 用已有手动记录选择设备

**只跑一次的短任务优先直接指定设备。** 如果已经有多次独立训练的计划，可以顺便记录各台设备的正式用时。dev44 增加 `--local-fallback interval`，只在本机比较单设备。默认行为和原来的 `auto` 仍保留。

在配有 MPS 的 Mac 上，以下示例使用原生 Transformer。先保留相同的输入长度、步数、线程数和计时设置。已有匹配记录时，可直接使用原历史目录，跳过四次手动训练。单独用 `--device` 运行不会收集这些记录。

```sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
forest_p_copy_history_demo() {
  python -B examples/train_transformer.py --cluster --local-single-trials \
    --steps 129 --sequence-cycle 4,12,4,12 --probe-repeats 5 --timing-window-steps 512 \
    --history-dir .training/manual-copy --probe-budget-seconds 0 "$@"
}
for seed in 81 82; do
  forest_p_copy_history_demo --seed "$seed" --fixed-device cpu
  forest_p_copy_history_demo --seed "$seed" --fixed-device mps
done
forest_p_copy_history_demo --seed 83 --local-fallback interval --preview-devices
forest_p_copy_history_demo --seed 83 --local-fallback interval --trace-startup
```

预览不启动训练。正式执行时看 `devices` 和 `local_fallback.reason`。每台设备至少要有两次独立手动记录，最多用最近五次。即使某台设备的一次计时很慢，也会保留在区间里。

- `separated_controls` 表示优选设备最慢的一次仍比最快对手的最佳记录省出所需余量，默认要求严格超过 5%。
- `uncertain_controls` 或 `insufficient_controls` 表示证据不足，沿用原回退顺序。设备和数据环境发生变化时，先重新核对。
- `fallback_slowdown` 表示连续两次正式回退都没有保持该优势，暂停使用这份偏好。自动回退耗时只用于撤销偏好，不能给其他设备投票。

固定设备、断点恢复、负载检查和更高优先级的可靠历史仍按原规则处理。详见[区间判断和恢复条件](DEVICE_SELECTION.md#如何判断手动用时区间)及[额外复测是否划算](benchmarks/MANUAL_HISTORY.md)。交付包顶层 README 单列了自然计时和人为延迟结果。

### 试跑已经开始还能省时间吗

可以。仅在本机两台合格设备中试一台时，才可显式开启中途检查。以下命令需要 `forest-p[hf]`，使用随机初始化的 GPT-2 和交替长度数据。目标 4.5 秒计入脚本启动，另给设备选择 0.30 秒软预算。

```sh
python -B examples/train_transformer.py --model gpt2 --cluster --local-single-trials --steps 129 \
  --sequence-cycle 32,128,32,128 --probe-repeats 5 --local-trial-order challenge \
  --guard-challenge-target --challenge-cutoff bound --selection-target-seconds 4.5 \
  --target-include-startup --probe-budget-seconds 0.30 --timing-window-steps 512 --trace-startup
```

| `--challenge-cutoff` | 如何判断 | 如何看结果 |
| --- | --- | --- |
| `off`（默认） | 试跑开始后完整测完 | 完整记录在 `probe_timing` |
| `elapsed` | 在冷步和后续同步窗口结束时重新检查时钟、根费用与已知的正式执行下限 | `probe_cutoff.checks` 给出每次判断的依据 |
| `bound` | 还计算当前评分公式可能给出的最小训练预测。即使余下样本都按零秒计，仍无法达到目标时提前结束试跑 | `partial_probe` 表示只完成一部分，`completed_candidates` 仍为零 |

**提前结束的只有试跑。** 正式训练仍从头按完整步数执行。最后一个窗口结束后按完整结果评分。中途检查不能保证实际达标，也不能证明回退设备更快。若只关心强制使用某台设备，继续使用 `--device` 或 `--fixed-device`。详见[判断顺序与边界](DEVICE_SELECTION.md#试跑中途检查)和[同质量对照](benchmarks/PROBE_CUTOFF.md)。

### 按周期改变输入长度

训练时输入长短交替，可以让试跑抽到短批和长批。下面使用相同的四步周期模式，分别训练原生 Transformer 和随机初始化的 GPT-2。第二条需要 `forest-p[hf]`。长度单位是每个样本的序列位置数。

```sh
python examples/train_transformer.py --device cpu --steps 129 --sequence-cycle 4,4,4,12
python examples/train_transformer.py --model gpt2 --cluster --local-single-trials --steps 129 --sequence-cycle 32,32,32,128 --probe-repeats 5 --local-trial-order challenge --guard-challenge-target --selection-target-seconds 3 --target-include-startup --probe-budget-seconds 0.30 --trace-startup
```

- 正式训练逐步执行完整周期。129 步包含 97 个短批和 32 个长批。GPT-2 每批 16 条序列，移位后共 113,136 个有效目标，见 `valid_tokens`。验证集使用固定长度。
- 若实际启动试跑，第二条命令抽取第 0、1、2、3、7、11 步，每种长度各测三次。`step_cycle.indices` 只描述抽样计划，完整试跑数看 `completed_candidates`，中途停止时看 `probe_cutoff.completed_steps`。只有一台合格设备时直接训练。
- 恢复时需保留完全相同的长度与顺序。可运行 `python -B benchmarks/check_cycle_resume.py --output cycle-resume.json`，在 CPU 上验证两种模型从第 3 步续训到第 7 步并对比模型和优化器状态。需要 `forest-p[hf]`。

dev42 的[预检对照](benchmarks/CHALLENGE_BUDGET.md)区分日常时间目标、刻意超时和显式预留。dev43 的[中途检查对照](benchmarks/PROBE_CUTOFF.md)覆盖固定、交替和长序列占多数的输入。交付包顶层 README 提供实测耗时、最差差距与恢复结果。

### 小模型先测 CPU

在有 MPS 的 Mac 上可以直接比较同一份输入。三条命令都启动新的 Python 进程。先看 `validation` 是否接近，再看从启动到退出的 `real` 时间。最后一条显示没有校准历史、也不付费试跑时的选择。

```sh
time python examples/train_transformer.py --device cpu --steps 512
time python examples/train_transformer.py --device mps --steps 512
time python examples/train_transformer.py --cluster --steps 512 --probe-budget-seconds 0 --explain-selection
```

若已知道用哪块设备，但还需要集群入口的报告，可以固定设备后比较两种启动方式。下面两次均使用 CPU。第一条启动独立工作进程，第二条允许单个正式工作进程复用当前进程。

```sh
time python examples/train_transformer.py --cluster --fixed-device cpu --steps 512 --seed 55751 --trace-startup
time python examples/train_transformer.py --cluster --fixed-device cpu --steps 512 --seed 55751 --trace-startup --inline-single
```

在 [dev37 候选版本的 28 次训练](benchmarks/SINGLE_LAUNCH.md)中，小型 Transformer 复用已有校准并在同进程执行，两轮共用 7.39 秒。若专门采集历史，合计 17.09 秒，固定 CPU 只用 7.35 秒。TinyDecoder 的固定 MPS 更快，零预算同进程执行相对固定 MPS 的差距中位数为 +4.52%，最差 +7.34%。每种模型只有两组，dev37 安装后的复测保留在交付包顶层 README。详见[同进程的适用条件和历史隔离](DEVICE_SELECTION.md#单设备是否需要独立进程)。

用 dev36 修复梯度上下文前的候选源码，在普通梯度环境下跑小型 Transformer 复制任务，固定 CPU 两次共用 **5.55 秒**，固定 M5 用 14.44 秒，零预算自动选择 M5 用 16.18 秒。已有两次短校准时，[直接复用](#直接复用历史校准)都选 CPU，共用 7.48 秒。若专门采集历史，还需加 11.98 秒。这个结论只适用于该输入和环境。大模型、长序列或微调任务需重新比较。

### 用历史误差决定是否再次试跑

当你已有同一任务的完整校准，又担心试跑的成本高于实际收益，可以用下面的命令检查历史依据。请把目录换成自己训练时的目录，沿用原来的主机、设备和线程配置。

```sh
python examples/train_transformer.py --cluster --steps 640 --expected-runs 1 --preview-devices \
  --history-dir .training/copy-history --cache-dir .training/copy-cache --probe-payback robust
```

查看 `estimate.robust_savings` 中每个组合的 `wins`、`reason` 和 `saving_seconds`。需要至少两份合格的完整计时，且同一组合获选过半，才对它计算收益。选择器会扣除计时波动与同一步数下不利的预测偏差。`candidate_error` 和 `fallback_error` 分别给出候选和跳过试跑时所用设备的样本数、偏差和扣除秒数。实际训练在 `plan.cost_prior.robust_savings` 中记录同一判断。命中缓存或没有可用历史时，可能没有这组字段。没有历史时仍按正常预算规则决定是否试跑，明确禁止新试跑可设 `--probe-budget-seconds 0`。

**目前建议继续保留零预算对照。** [此前 24 次实测](benchmarks/ROBUST_PROBE.md)中，两个 640 步作业都有两条短校准看好联合，`robust` 仍批准重新试跑，累计比零预算多用 10.882 秒。宽模型的两次 128 步作业里，默认和 `robust` 均跳过试跑，三条自动路径都用单 M5。没有观察到新策略稳定加速。`robust` 只判断试跑是否值得付费，通过后按新计时选择设备。默认仍为 `optimistic`。

**短校准能支持多长的预测？** 可选的 `--probe-payback observed` 进一步检查各组过去实际完成的训练。已用 `--history-dir` 记录过同类任务时，可先预览。新训练同时传入 `--explain-selection` 才会收集可用的正式循环耗时。

```sh
python examples/train_transformer.py --cluster --preview-devices --steps 512 \
  --history-dir .training/copy-history --probe-payback observed
```

在 `estimate.observed_savings` 中，`limited_horizon` 表示某一侧的正式训练记录不足，超出旧任务长度的收益被限制。推荐先看 `fallback_ranks`，确认跳过后会用哪台设备。已有可信校准时，也可显式启用 `--reuse-calibrations` 尝试直接复用。

[26 组历史回放和 14 次候选源码训练](benchmarks/OBSERVED_PAYBACK.md)给出了两种不同结果。旧记录中，限制外推可避开两次累计亏损 10.88 秒的试跑。候选源码训练中，两次重测都选中 CPU，合计比限制外推后直接用 M5 快 1.68 秒。因此保留现有默认值。详见[计时要求和回退规则](DEVICE_SELECTION.md#短校准能支持多长的预测)。

无需训练即可查看汇总，在解压后的源码目录运行 `python -B -S benchmarks/check_robust_probe.py --summary`。完整[设备选择指南](DEVICE_SELECTION.md)列出历史有效性、负载检查、变长输入和恢复选项。

### 核对多次训练有没有省时

**[四次连续实测](benchmarks/REPEAT_TRAINING.md)没有回本。** 早前两份历史预测 `eligible` 在 4 次 384 步训练中能比零预算省 0.153 秒。实际两者都用单 M5，`eligible` 第一次试跑、后三次命中缓存，最终多用 2.479 秒。四次手动单 M5 合计 119.320 秒，零预算 119.757 秒，默认策略 122.361 秒，`eligible` 122.236 秒。为沿用原始历史，这 20 次训练使用 dev30 的原校准环境。dev31 新增的计费模块独立于训练。

`estimate.minimum_runs` 是按既有计时推算的门槛。要核对真实收益，用 `forest_p.payback` 比较两条路径的实际记录。安装基础包就能运行。先在解压后的源码目录中复核[连续四次训练的记录](benchmarks/REPEAT_TRAINING.md)，再导出零预算与 `eligible` 的配对输入，交给安装包里的工具。

```sh
python -B -S benchmarks/check_repeat_training.py --export eligible > payback-input.json
python -B -m forest_p.payback payback-input.json
```

在自己的脚本中可用 `Run` 记录整条命令的实耗。下方是一个演算例子。两次训练合计恰好打平，第三次才开始省时。

```python
from forest_p.payback import Run, compare_runs

baseline = [Run(str(i), 5.0, 0.3, 80) for i in range(3)]
candidate = [
    Run("0", 7.0, 0.3, 80, source="measured", selection_seconds=3.0),
    Run("1", 3.0, 0.3, 80, source="cache", selection_seconds=0.01),
    Run("2", 3.0, 0.3, 80, source="cache", selection_seconds=0.01),
]
result = compare_runs(baseline, candidate)
print(result["total_saving_seconds"], result["positive_since_run"])  # 2.0 3
```

- 前四个参数是任务标识、启动至退出的秒数、最终验证损失、实际完成的步数。同一任务在两边使用相同标识和顺序。调用方需保证模型、初值、训练输入和验证集可比。重复同一任务时把次序写入标识。
- `selection_seconds` 是整项实耗的组成部分，不会重复扣费。专门为候选路径做的额外采集或预览，可传给 `candidate_setup_seconds`。基准路径也可用 `baseline_setup_seconds` 计入额外费用。
- 默认要求每对任务步数相同且损失差不超过 `0.0002`。提前停止的任务可以改用 `target_loss`，要求双方最终损失均不超过目标，允许步数不同。缺失、重复、乱序或质量不符会导致整组比较失败。
- `total_saving_seconds` 为正才表示整组节省了时间。`first_positive_run` 是首次累计领先的轮次，`positive_since_run` 是到最后一轮仍保持领先的起点。若一度更快但最后没有领先，后者为空。`trajectory` 保留每轮结果。`total_gap_percent` 为正表示候选更慢。

### 按训练预算选择设备

`cluster.launch` 默认使用全部已登记设备。要让它选择设备，传入 `device_selection=AutoDevices(...)`。使用 TinyDecoder 时，先[准备语料](#准备-tinydecoder-语料)，从源码根目录用新的缓存目录运行下面的零预算对照。切换到自动试跑时去掉 `--probe-budget-seconds 0` 并换一个输出路径。

```sh
python benchmarks/hybrid_decoder_scaling.py --mode cluster --steps 128 --batch 64 \
  --device-policy auto --probe-budget-seconds 0 --selection-cache .training/first-cache \
  --output .training/first-128.json
```

先看 `device_selection.source` 和 `selected_ranks`，再核对 `plan.skip_reason`、`calibration_seconds` 和最终验证损失。零预算禁止新的试跑，仍可使用已有缓存。候选需要满足数据根和设备容量限制。默认评分要求联合相对最快入选单设备的预计节省同时超过 5% 和测量波动余量。

| 接下来要决定的事 | 详细说明 |
| --- | --- |
| 允许试跑多久、如何指定候选和根节点 | [参数表与选择顺序](DEVICE_SELECTION.md#按训练预算选择设备) |
| 已有历史，是否值得为长任务重测 | [试跑成本与收益](DEVICE_SELECTION.md#用历史判断试跑能否省时) · [缓存与校准分歧](DEVICE_SELECTION.md#缓存和历史给出不同建议时) |
| 训练可能提前达标、输入长度会变化 | [预计步数](DEVICE_SELECTION.md#训练可能提前结束时) · [输入周期](DEVICE_SELECTION.md#序列长度按周期变化时怎么选设备) |
| CPU 中途变忙或上次训练失败 | [负载变化](DEVICE_SELECTION.md#cpu-负载变化) · [失败后恢复](DEVICE_SELECTION.md#跨步数失败后的恢复) · [历史写入](DEVICE_SELECTION.md#查看这次训练有没有写入历史) |

### Windows 单机训练

**CPU 与 NVIDIA GPU 协同训练**时，可以分别设置两个进程的 PyTorch 算子内线程数。历史版本在 i7-13700KF 和 RTX 4080 上运行 TinyDecoder，CPU 进程用 12 个线程、CUDA 进程用 4 个主机线程，相比两进程各用 16 个线程，全局批量 64 和 512 的配对吞吐分别提高 9.53% 和 8.90%。每档各测 4 个种子、每次 8 步。当前版本的 Windows 吞吐待复测，其他机器可按实际核心数调整。

准备好语料后，在 PowerShell 中用同一份输入和初始权重分别测量线程调整和批量梯度上传。每次复测使用新目录。

```powershell
$dir = ".training/win-" + [guid]::NewGuid().ToString("N")
$job = @("--batch", "64", "--steps", "8", "--seed", "4801", "--fixture", "$dir/input.pt")
python benchmarks/hybrid_decoder_scaling.py @job --make-fixture
$pair = @("--mode", "cluster", "--expect-devices", "cuda,cpu", "--microbatches", "32,8")
python benchmarks/hybrid_decoder_scaling.py @job @pair --cpu-threads 16 --output "$dir/base.json"
python benchmarks/hybrid_decoder_scaling.py @job @pair --cpu-threads 12 --cuda-host-threads 4 --output "$dir/split.json"
python benchmarks/hybrid_decoder_scaling.py @job @pair --cpu-threads 12 --cuda-host-threads 4 --cuda-bulk-gradients --output "$dir/bulk.json"
```

对照报告中的 `fixture_identity`、`cpu_threads_by_rank`、`tokens_per_second` 和 `validation.loss`。线程数按 CUDA、CPU 的顺序排列。接入自己的训练任务时，可向 `cluster.launch` 传入 `cpu_thread_budget=12, cuda_host_thread_budget=4`。这两个参数是上限，启动器会保留已有的线程环境配置。

同机 CUDA 主进程和 CPU 进程协商好共享内存后，可以直接读取对方的梯度和权重。可选的 `ctx.trainer(..., cuda_bulk_gradients=True)` 将符合条件的 FP32 AdamW 梯度合并上传，再拆到独立显存。该路径需要额外的临时显存。算子缺失、梯度不齐或临时分配失败时，训练器回到逐参数上传。用 `cuda_bulk_gradient_steps` 核对实际使用批量上传的步数。`workers[].cuda_memory` 记录每个 CUDA 进程的 PyTorch 显存分配和保留量，包括训练前的基线、训练峰值及增量。[启动器](python/forest_p/cluster.py) · [梯度归并](python/forest_p/hybrid.py)

**单卡训练**可用 `python benchmarks/train.py smoke --device cuda --precision bf16 --data .training/tiny-shakespeare.txt` 检查训练和恢复。固定长度输入只收集抽中的行，CUDA 在当前流上提交非阻塞传输。BF16 验证在一轮内复用权重转换，更新模型前退出该轮自动混合精度上下文。[单卡训练与验证](benchmarks/tiny_decoder.py)

### 开始前检查远程设备

每次开始本项目的工作，先在项目根目录运行[只读检查](benchmarks/check_nodes.py)，按本次结果区分已连接、需要认证与其他异常。检查结果只反映当时的会话状态。本地的 CPU、MPS 和 CUDA 设备另用 `forest-p devices` 查看。

```sh
python3 -IBS benchmarks/check_nodes.py
```

它读取可信的私有清单 `.training/nodes/<节点名>/node.json`。每个节点在同一目录保存 SSH 配置，登记示例如下。

```json
{"name":"training-mac","hostname":"training-mac.local","ssh_config":"ssh.conf","control_socket":"mac.sock"}
```

`name` 是 SSH 配置里的别名，`hostname` 是预先核实的远端主机名。`control_socket` 可选，指定 `.training/nodes/` 下已登录的 SSH 主连接套接字文件名。请事先核实主机密钥。清单、凭据和套接字仅在本机保存。

- `ready` 表示已登录且远端主机名与登记值一致。`via=session` 使用现有会话，`via=batch` 使用非交互登录。
- `login_required` 表示 SSH 服务有响应，但当前需要其他认证方式。已失效的会话不能作为连接成功的依据。超时和网络不可达分别显示 `timeout` 和 `unreachable`。
- `identity_mismatch` 或 `host_key_failed` 需要先核对设备身份。`invalid_config` 和 `check_error` 表示登记或执行异常。脚本不会询问密码、安装软件、修改主机密钥或启动训练。
- 只在要求全部节点就绪的作业前加 `--require-all`。此时清单为空或有任何节点未就绪都会返回非零退出码。SSH 连通后还需另行核对训练环境和设备能力。

### 多节点

在同一份配置里填入各主机的名称。节点数量由 `nodes` 的条目数决定，列表顺序对应从 0 开始的节点编号。每台主机可用 `python -c "import socket; print(socket.gethostname())"` 查询自己的名称。

例如，将 `nodes` 改为 `["macbook", "ubuntu"]`，在配置顶层设置 `"master_addr": "192.168.1.10"` 和 `"master_port": 29500`。地址用第一台主机的实际局域网 IP，端口需能被其他主机访问。各台主机使用同一份源码和配置，从源码根目录分别运行：

```sh
python benchmarks/hybrid_decoder_scaling.py --config examples/cluster.json
```

启动器按本机主机名确定节点编号。节点 0 同步训练数据与初始权重，并按 `benchmark.output` 写入报告。每次重跑更新 `prefix` 和输出路径。

单节点和多节点报告均可通过 `workers` 查看各节点、设备和实际样本数，通过 `history[].allocations` 查看每步分片。

接入自定义训练时，从 `forest_p.cluster` 导入 `launch` 和 `load_cluster_config`，用 `launch(train, **load_cluster_config("examples/cluster.json").launch_kwargs())` 启动。各工作进程通过 `ctx.trainer` 建立训练器，调用 `step` 处理分到的样本。

### 两台 Mac 联合训练

**先区分任务能否独立进行。** 单个模型的一次训练需要同步参数。不同种子可以独立训练。[双任务入口](examples/qwen_mac_queue.py)在已配置的两台 Mac 上支持指定分工、按历史调度和只预览计划。使用本轮源码或补充包，按[准备与复现步骤](benchmarks/QWEN_MAC_QUEUE.md)配置两个工作环境和已认证的 SSH 主连接。没有合格历史时，自动模式默认在本机串行。辅助机启动前缺席时不会把任务交给它。

在 dev50 通用 wheel 完成交付验收后，用同一份 wheel 补测了 M5 主机和 M4 辅助机。M5 托管优化器和 TCPStore。两端仅使用回环地址，通过临时 SSH 反向隧道连接。工作区中已配置这对设备时，可在根目录执行下方命令，按终端提示登录。此配置仅供已登记的工作区使用，安装包不包含连接资料。普通 `forest-p train` 仍然是本机入口。

```sh
.training/dev50/install-lora/bin/python -B .training/nodes/mac-m4/run_pair.py --transformer
```

默认两端各用一块 GPU。追加 `--devices mps cpu` 可让 M4 使用 CPU。每次作业使用新前缀，结束后关闭隧道。其他工作区可按上节配置主机名，在两端给 `launch` 传入相同的 `device_selection=AutoDevices(None, 4, "mac-forecast-v1", root_node=0, fixed_devices=("mps", "mps"))`。仅在两个已登记的进程中使用相同任务，并根据实际网络设置会合地址。

| 合成任务 | 固定设备组合（M5、M4） | 核对结果 |
| --- | --- | --- |
| 线性回归，每台负责不同坐标的梯度 | GPU＋GPU 两次、GPU＋CPU、CPU＋GPU | 每次各处理 32 个样本，四步参数和损失均与整批参考一致 |
| [时序预测 Transformer](examples/forecast.py)，每步 7 个样本 | GPU＋GPU、GPU＋CPU 各一次 | 四步各处理 14 个样本，每步覆盖全部样本且无重复，两端最终权重摘要一致 |

两次 Transformer 的整批 CPU 对照中，模型状态最大差为 `2.98e-8`，优化器状态最大差为 `8.94e-8`，验证差为 `5.96e-8`。首次线性任务连接早于根端就绪，重试后通过。后续运行先确认根端已监听。详见[六次脱敏记录](benchmarks/mac-pair-dev50.json)。

**短任务先看单机总时间。** 后续[双机自动选择对照](benchmarks/MAC_ROUTES.md)把上述时序预测延长至 12 步，另用两个留出种子比较四种单设备、双 GPU、现场试跑、缓存和启动前按历史选机。直接启动 M4 CPU 用时 1.120 和 1.047 秒。强制试跑和缓存都选对了设备，但缓存命中后仍要启动双机协调进程。只给调度进程安装基础包，另用 `--worker-python` 指定训练环境，十组同设备对照中位节省 0.977 秒。此时按历史启动仍比最快直接启动慢 46.17%（中位数），最差慢 51.97%。保留直接指定设备的入口。该时序预测实验没有模拟断线。跨机 Qwen 另见[双 Mac 微调对照](benchmarks/QWEN_MACS.md)。

在同版工作区离线复核 54 条记录，无需登录远端或安装 PyTorch。

```sh
python -B -S benchmarks/check_mac_routes.py
```

### 三机联训与恢复

两轮实测使用同一个[时序预测 Transformer](examples/forecast.py)。固定 M5 MPS、M4 MPS、Ubuntu CPU 各一个训练进程，M5 负责优化器和断点。连续训练四步，三机分别处理 10、9、9 个样本，每步 7 个样本各使用一次。各端最终权重摘要一致。

第 2 步提交后让 Ubuntu 训练子进程退出，三个启动器均报告失败。从同一快照分两路重启。

| 恢复方式 | 两轮结果 |
| --- | --- |
| 原三机重新启动 | 从第 3 步开始，最终权重摘要与连续训练完全一致 |
| 只启动两台 Mac | 默认在读取训练样本前拒绝。显式允许缩机后，两机各累计 12 个样本，Ubuntu 已处理的 4 个仍计入历史。完成后再次重启只做验证 |

缩机改变浮点归并顺序，权重与三机连续训练有细微差异。所有完成阶段与独立 CPU 整批参考的最大验证差为 `5.96e-8`。这里测的是训练子进程退出，网络和物理主机保持在线。两轮均为固定组合，尚未比较三机与单机的速度。详见[实测记录与复跑步骤](benchmarks/CLUSTER_RECOVERY.md)。

```sh
python -B -S benchmarks/check_cluster_recovery.py
```

### 三台主机如何分工

**对这组小型 Transformer，单次短训练优先用单机。** 在已经启动的调度进程里，两个留出种子的 12 步训练，Ubuntu CPU 直接运行中位用时 1.065 秒。按历史先选主机再启动用了 1.078 秒，三机全部加入训练用了 4.776 秒。现场试跑和缓存复用都选到了 Ubuntu，仍分别用了 20.272 秒和 4.009 秒。特意采集两轮完整手动对照另需约 40 秒。

三个不同种子各跑 48 步时，三台 CPU 分别跑一个实验和 M4 CPU 在同一进程连续跑三个实验各赢一轮。两轮按历史分工与当轮最快手动方案的差距中位数为 4.67%，最差 5.63%。另用四组新种子计入调度进程启动后，默认分工相对两个手动对照中较快一项最差慢 16.95%。目前没有稳定提速的证据。

[提交示例](examples/fleet_request.py)在启动训练前检查已有 SSH 连接，只比较有合格历史的方案。可以手动指定，或用 `--plan-only` 预览。没有历史时默认使用本机 CPU。缺席的辅助机不会被选入，训练开始后的失败不会自动重交。可选 `--conservative` 要求多设备方案在两边都重复实测、按已观察到的最不利耗时对比时仍有超过 5% 的收益。详见[部署方法、命令和 106 次提交的实测结果](benchmarks/FLEET.md)。

```sh
python -B -S benchmarks/check_fleet.py
```

### 辅助机可能缺席时

[可选主机示例](examples/optional_hosts.py) 演示一台必需主机与一台可选主机。两台机器共享同一 FileStore 文件，作业间更换文件和前缀。可先单独运行节点 0。需要辅助机时，让节点 1 在登记窗口内用相同参数启动，只把 `--node 0` 改成 `--node 1`。

```sh
python examples/optional_hosts.py --node 0 --store .training/join-01 --prefix trial-01
```

`forest_p.elastic.launch` 由必需主机承载根与 Store，返回登记结果和压缩编号后的训练名单。默认示例等待 5 秒。宽限为零时只使用必需主机。名单确定后迟到的辅助机返回空训练名单，已入选者中途掉线会中止本次训练。

如果有多台必需主机，首次运行就可以在所有主机上设置 `required_first=True`。例如必需主机 4、7 与可选主机 1 将按 4、7、1 入组，失去 1 后仍能保留 4、7。默认排序保持不变。参见[调用示例与三进程 Qwen2 LoRA 故障实测](benchmarks/REQUIRED_HOSTS.md)。本机 CPU 和 MPS 均通过，尚未在本版上复核物理多机。

重启用新前缀。若只缺少原名单末尾的一组参与者，可在集群中显式设置 `Checkpoints(..., resume=True, allow_shrink=True)`。必须保留原根，剩余 rank、主机标识、设备与微批设置逐项匹配。此模式保留全局数据游标和存活参与者的随机状态。分片变化可能改变浮点累加和 dropout 结果。报告保留原始分片宽度，退出者处理的历史样本计入 `retired_samples_by_rank`。暂不支持运行中热插拔、换根、扩容或重新排列成员。

### 复用实验记录

从源码目录安装 `.[torch]` 后，可以直接运行[示例](examples/experiment_history.py)。以下两条命令各执行一组 3 步和 5 步的 Transformer 训练，无需下载权重或数据。第一轮固定 CPU，第二轮用历史预估并实际执行。打印的 `predicted_s` 是预计执行时间，`makespan_seconds` 是执行器实耗。

```sh
python examples/experiment_history.py --mode primary
python examples/experiment_history.py --mode auto
```

在支持 MPS 的 Mac 上，可以用下面的短作业核对真实分配。每条命令都会训练。依次记录 M5 上两个任务的独跑耗时、较短任务在 CPU 上的独跑耗时、两个任务一起启动的总时间。最后一条让规划器选方案。是否并发取决于这台机器的实际记录。

```sh
python examples/experiment_history.py --device mps --mode primary
python examples/experiment_history.py --device mps --mode helper
python examples/experiment_history.py --device mps --mode pair
python examples/experiment_history.py --device mps --mode auto
```

在自己的脚本中，用 `ExperimentHistory.run` 记录固定分工，`plan` 对比可行方案，`execute` 执行选中的计划。单项独跑、并发执行和同一进程内串行微调的成本可能相差很大。只在硬件、负载和验收条件可比时复用计时。

完整命令、配置和回退规则见[实验调度指南](EXPERIMENT_GUIDE.md)。

| 你想解决的问题 | 从哪里开始 |
| --- | --- |
| 不清楚还要跑哪些对照 | [查看记录是否可用](EXPERIMENT_GUIDE.md#先看哪些记录可用) · [检查缺少的计时](EXPERIMENT_GUIDE.md#提交前检查缺少哪些计时) |
| 每次都运行同一批实验 | [整组复用](EXPERIMENT_GUIDE.md#直接复用整组计时) · [用下一组任务确认计时](EXPERIMENT_GUIDE.md#用下一组任务确认计时) |
| 想控制额外的采集成本 | [计算预计需要重复多少次](EXPERIMENT_GUIDE.md#估算历史采集成本) · [比较同进程串行](EXPERIMENT_GUIDE.md#把同进程串行加入调度) |
| CPU 还要同时处理其他任务 | [按负载分开记录](EXPERIMENT_GUIDE.md#按负载分开记录所有设备) · [任务中途变忙](EXPERIMENT_GUIDE.md#一组实验中途变忙时) |
| 没有合格推荐 | [检查预测与实耗](EXPERIMENT_GUIDE.md#如何判断预测的可靠性) · [指定备用分工](EXPERIMENT_GUIDE.md#历史不足时使用指定的备用分工) |

### 多个实验如何分配

从解压的源码目录运行。两个示例都只回放记录，安装基础包即可。第二个命令会核对 30 次预训练微调对照与 4 次实际重跑的报告。

```sh
python examples/plan_experiments.py
python benchmarks/plan_qwen_jobs.py
```

[规划器](python/forest_p/experiments.py) 比较四种方案。固定单设备和固定联合都逐个完成任务。独立方案让每项任务占用一个设备。混合方案还允许某项任务同时占用多个设备。名称相同的资源互斥。默认只有预计节省超过 5% 才放弃可行的固定单设备。用 `strategy` 指定方案，或用 `overrides` 指定某项的设备。手动选择同样需要可用设备和合格质量。

下面用简化计时展示两项任务的分配。单项耗时应包含启动、训练、验证、重试与退出。并发耗时从启动第一项计到最后一项结束。

```python
from forest_p.experiments import ConcurrentEstimate, RunEstimate, plan_experiments

jobs = {
    name: [RunEstimate(("mps",), 13, quality_ok=True),
           RunEstimate(("cpu",), 19, quality_ok=True),
           RunEstimate(("mps", "cpu"), 16, quality_ok=True)]
    for name in ("first", "second")
}
pair = ConcurrentEstimate((("first", ("cpu",)), ("second", ("mps",))), 22, quality_ok=True)
plan = plan_experiments(jobs, concurrent=[pair])
print(plan["selected"], plan["plans"][plan["selected"]]["makespan_seconds"])
```

- 传入 `concurrent=[...]` 时，只让有合格实测的任务与设备组合并发。整个批次完成后才开始下一批。传入空列表时依次运行。省略参数会按各设备单独运行的耗时估算并发速度，对共享内存和带宽的设备可能过于乐观。
- `fastest` 是预测最快的方案，`selected` 是考虑切换门槛和显式设置后的建议。结果为空时查看 `missing_tasks`、`excluded` 和 `concurrent_evidence`。小规模搜索标记为 `exact`，超过搜索预算后可能采用 `greedy`，此时不保证最优。
- 需要执行时调用 `from forest_p.experiments import execute_plan`，然后调用 `execute_plan(plan, run, max_retries=1)`。提供同步函数 `run(task, resources, attempt)`，尝试编号从 1 开始。函数完成训练、验证并释放设备后返回含布尔值 `quality_ok` 的字典。默认不重试。失败会记录在 `failed_tasks` 与各项的 `attempts`，其他任务继续。
- 回调由同进程线程池调度。调用方负责进程隔离、绑定设备和管理检查点，避免多个训练直接共享全局随机状态。资源互斥只在这次调度内生效。[运行真实 Qwen 对照](benchmarks/EXPERIMENT_VALIDATION.md#复现) 使用独立子进程并逐步核对质量。

## 验证与性能对照

第八轮修复[跨版本复核](benchmarks/DEV54_COMPAT.md)，增加 8 项测试。CPython 3.10.21 和最低训练依赖的通用版共执行 2,590 个测试方法，2,515 个通过，75 个含跳过项，无失败。CPython 3.13.14 的通用版和原生扩展版各执行相同的 2,590 项，分别通过 2,557 和 2,573 项，跳过 33 和 17 项，均无失败。在仓库根目录运行 `python3 -IBS benchmarks/check_dev54.py`，可离线复核[随源码提供的 15 份记录](#首次安装前核对源码)。

第七轮增加 15 项记录写入和离线核对测试。通用版和原生扩展版各执行 2,582 项 Python 回归，分别通过 2,549 和 2,565 项，跳过 33 和 17 项，均无失败。共同的 17 个跳过项需要 CUDA 或 Linux 共享内存。

第六轮增加 25 项队列测试，通用版与原生扩展版各执行 2,567 项 Python 回归，分别通过 2,534 和 2,550 项，跳过 33 和 17 项，均无失败。队列补充包中的 `VALIDATION.json` 记录两种构建的跳过原因和实验结果。

第五轮封包时，dev54 通用与原生扩展两种构建各执行 2,542 项 Python 回归，分别通过 2,509 和 2,525 项，跳过 33 和 17 项，均无失败。[交付复核](benchmarks/DEV54.md)列出安装、同包检查、实测与迁移步骤。完整包的 `receipts` 目录保留最终构建的记录。

历史上，dev53 两种构建各运行 2,466 项 Python 回归，比 dev52 上次验收各增加 24 项。通用版通过 2,433 项、跳过 33 项，Apple Silicon 原生扩展版通过 2,449 项、跳过 17 项。两版均无失败。跳过项涉及 CUDA、Linux 共享内存和可选原生编解码器。该历史版本交付包内的 `receipts/resume-root.json` 记录 CPU、MPS 辅助进程退出演示和三个 Qwen 旧断点的本地续训。解开随包源码后进入源码目录，运行 `python -IBS benchmarks/validate_resume_root.py --check ../receipts/resume-root.json` 即可离线复算。另见[重跑步骤和验证边界](benchmarks/RESUME_ROOT.md)。

[连续复用与缓存到期](benchmarks/REPEAT_TRAINING.md)提供了 20 次训练的原始统计和离线复核方法。若机器有一个加速器和 CPU，以下第一条命令会启动 8 次小型 Transformer 训练，核对首次校准、缓存命中、到期后重新校准和再次命中。第二条只做预览，对比同一 Python 进程内调用与独立启动命令的开销。两项均不需要外部语料。

```sh
python -B benchmarks/validate_repeat_training.py
python -B benchmarks/validate_preview_overhead.py --repeats 5
```

[预览和成本对照](benchmarks/PREVIEW.md)包含 16 次训练与 16 次独立预览，12 次使用相同参数的启动判断均与正式运行一致。另有 4 次只改变预计重复次数。需要验证自己安装的版本时，在仅有一个加速器及 CPU 的机器上执行下列命令。它会真实运行变长、提前达标、保存和恢复，另外检查 7 次预览前后的工作目录。

```sh
python -B benchmarks/validate_preview.py --data .training/tiny-shakespeare.txt
```

[试跑预算与分段计时](benchmarks/PROBE_BUDGET.md)覆盖 16 次实机训练。**对这两组短任务，零秒预算是最快的自动路径。** 两组 TinyDecoder 各训练 128 步，各组内验证损失完全一致。在明确要求试跑、预算六秒时，按已测成本提前结束比原策略分别少用 4.545 和 6.572 秒。两组都只完成了部分候选，未产生新校准。相对最快固定对照，开启预估的耗时差中位数为 +28.48%，最差 +28.59%。零秒预算为 −4.37%，最差 +0.65%。需要完整比较时应预留足够时间。样本只有一台 Mac 和两个种子，无法由此预测更长任务、不同设备和网络下的结果。

[CPU 负载和历史写入实测](benchmarks/LOAD_AGREEMENT.md)覆盖 12 次训练。4 次 128 步采集中，2 次因启动负载跳过写入，2 次保存了完整校准。两组 320 步任务都由单 M5 最快。严格复核一次接受两份校准的一致建议，另一次因读数不确定回退到单 M5。相对最快固定方案，严格复核耗时差中位数 +1.98%，最差 +2.55%，直接读缓存分别为 +3.30%、+4.08%。同组最大验证损失差约 2.38×10⁻⁷。上述差距未计入专门采集所需的 100.514 秒。本轮没有采纳联合训练，无法证明额外校准有净收益。

[多次校准一致性实测](benchmarks/CALIBRATION_AGREEMENT.md)覆盖两次 128 步采集和四组 320、512 步对照，共 22 次训练。两份计时对当前预算的建议相反。单份缓存有两组误选联合，严格复核和直接回退均选中单 M5。严格复核相对最快固定对照的耗时差中位数 +0.54%，最差 +7.85%，直接回退分别为 +0.44%、+3.18%。同种子最大验证损失差约 2.38×10⁻⁷。已有多份记录时可按需开启。为这几次任务专门增加校准仍无法收回时间成本。

[Qwen 双端预检与实测](benchmarks/QWEN_PREFLIGHT.md)用两条独立命令验证了 TCP 回环通信。种子或检查点间隔不同时，双方都报出具体字段，没有生成成功报告。另用真实 Qwen2.5-0.5B 做三次两步 Q/V LoRA 微调，最终验证损失最大差约 0.00006243。本次单 CPU、单 M5、同机联合分别耗时 9.76、9.84、11.59 秒。这个短任务主要花时间在训练循环之外。

[新一轮 TinyDecoder 对照](benchmarks/CPU_SWITCH_VALIDATION.md)含两次 128 步采集、三组共 12 次 768 步训练。开启负载检查相对各组最快固定对照的耗时差中位数为 −0.76%，最差 +1.79%，最大验证损失差约 1.19×10⁻⁷。撤压组的三次联合耗时相差超过 11 秒。样本特意筛选了建议联合的缓存，日常使用能否提速仍需按任务验证。可用 `python -B -S benchmarks/check_cpu_switch.py` 离线复核。

[六轮交错对照](benchmarks/CONFIRMATION_VALIDATION.md)用固定输入完成 104 次原生 Transformer 训练。自动提交六次均选中最快的同进程串行，耗时差距中位数 +0.77%，最差 +2.70%。各轮自动和最快对照的实际分工一致，耗时波动不能归因为策略提速。自动提交共耗时 18.887 秒，全部预定工作另用 71.598 秒。如果预定工作只为获取计时，直接按已知分工执行更省时。Qwen 的区间检查使用上一轮历史，没有重跑预训练微调。

[独立漂移验证](benchmarks/CONFIRMATION_VALIDATION.md#独立的漂移与恢复验证)另含 20 次训练。首次计划在第三组加入延迟，第二组已自然变慢，测试在注入前停止。保留历史，正常任务连续确认三次后重新具备并发资格。在新目录重做受控测试，延迟消失后的第二组正常配对才恢复资格。两段均不计入速度对照。

[复用已有并发记录](benchmarks/REUSE_VALIDATION.md)覆盖 77 次有效 Qwen 微调，120 次同种子比较通过。前提是已有 16 项正常实验记录。六组新任务用 `--reuse-pair` 对应的策略共耗时 141.915 秒，固定并发 139.409 秒，另做一次 CPU 采集再由默认策略安排共 199.358 秒，含 17.682 秒额外采集。复用策略相对每组最快固定分工慢 3.38%（中位数），最差慢 36.46%。最后一组的固定逐次对照因中断重测，排除整组后复用与固定并发的排名反转。已知稳定分工时可直接手动执行。整组复用仍需显式开启。

[重复分工与采集成本](benchmarks/PAYBACK_VALIDATION.md)覆盖 45 次预训练 Qwen 微调，84 次同种子比较通过。两组自动都选中最快的 CPU 与 M5 独立并发，耗时共 37.511 秒。固定并发两次中位数按组合计 44.791 秒。第一组运行相同分工时启动和加载耗时明显不同，无法将差距归因于算法。若为这两组任务专门采集历史，合计变成 226.999 秒。**已有明确分工时直接执行，日常实验可顺带积累计时。** 实测使用已安装的 dev13，dev14 的预算估算用同一历史离线复核。

[近期与过期历史对照](benchmarks/RECENCY_VALIDATION.md)覆盖 34 次 Qwen 微调，40 次同种子比较通过。两份近期历史均选中独立并发，合计 39.385 秒。两份人为过期的副本均由脚本手动串行补位，合计 46.934 秒。单独采集历史用了 173.566 秒。计时来自已安装的 dev12，两组样本无法证明稳定加速。dev13 的时钟保护另有自动化回归。

[负载复测](benchmarks/CPU_RECHECK.md)使用已安装的 dev12 完成 27 次 Qwen 微调，24 次同种子质量比较通过。两次自动请求中，一次在逐次启动和独立并发之间选中更快的并发分工，一次因历史过期由脚本手动补位。计入规划与执行后，相对同组最快固定对照的耗时差中位数为 +12.78%，最差 +13.77%。单独采集历史用时 134.176 秒。另测 72 组 CPU 读数，保守复测未增加可判定的读数。保持现有默认策略。

dev52 的检查点并发测试可用 `python -IB benchmarks/validate_checkpoint_writer.py --device cpu --output writer-cpu.json` 重跑，需要安装带 PyTorch 的包。将 `cpu` 换为 `mps` 并使用新文件名即可测试 Apple GPU。安装基础 wheel 后运行 `python -IB benchmarks/check_qwen_ssh.py --check-sources` 可以离线核验[双 Mac 接管记录](benchmarks/QWEN_SSH.md)。复算旧记录时会对照两份当时的脚本快照。复核新版[双连接中断、重连及九份适配器重载](benchmarks/QWEN_RECONNECT.md)请运行以下命令。

```sh
python -IB benchmarks/check_qwen_reconnect.py --check-sources \
  --reload benchmarks/qwen-reconnect-cpu.json --reload benchmarks/qwen-reconnect-mps.json
```

在解压后的源码目录中，使用 `python benchmarks/check_installation.py` 可一次核对安装和原有 40 份归档。另用 `python -BS benchmarks/check_qwen_resume_cost.py --check-sources` 复算 dev51 的恢复对照。本轮源码和 dev51 双机补充包还可以用 `python -IB benchmarks/check_qwen_mac_queue.py --check-sources` 复核双任务记录，需要安装 dev51 基础包。冷启动交付补充包使用 `python -IB benchmarks/check_qwen_cold.py --check-sources` 复核。冷启动交付一轮通过了 347 项相关回归。

历史版本的双 Mac 断点恢复补充包 `forest-p-0.5.0.dev51-qwen-recovery.zip` 附带同版 wheel、示例、实测记录和复核工具。安装随包 wheel 后运行 `python -IB benchmarks/check_qwen_link.py --check-sources`。该轮 447 项相关回归全部通过，已在全新环境离线安装并复核，结果与原始汇总逐字节相同。下列命令用于单独复查。

```sh
python -B -S benchmarks/check_explained_selection.py --summary
python -B -S benchmarks/analyze_selection_errors.py --summary
python -B -S benchmarks/check_direct_reuse.py --summary
python -B -S benchmarks/check_direct_short.py --summary
python -B -S benchmarks/check_prior_reuse.py
python -B -S benchmarks/check_robust_probe.py --summary
python -B -S benchmarks/observed_archive.py --summary
python -B -S benchmarks/robust_archive.py
python -B -S benchmarks/check_repeat_training.py
python -B -S benchmarks/check_preview.py
python -B -S benchmarks/check_preview.py --previous
python -B -S benchmarks/check_training_shift.py
python -B -S benchmarks/check_history_shift.py
python -B -S benchmarks/check_expected_steps.py
python -B -S benchmarks/check_probe_payback.py
python -B -S benchmarks/check_probe_windows.py
python -B -S benchmarks/check_launch_cost.py
python -B -S benchmarks/check_probe_boundary.py
python -B -S benchmarks/check_step_cycle.py
python -B -S benchmarks/check_probe_history.py
python -B -S benchmarks/check_probe_budget.py
python -B -S benchmarks/check_load_agreement.py
python -B -S benchmarks/check_calibration_agreement.py
python -B -S benchmarks/check_cpu_switch.py
python -B -S benchmarks/check_confirmation.py
python -B -S benchmarks/check_confirmation_recovery.py
python -B -S benchmarks/check_qwen_confirmation.py
python -B -S benchmarks/check_qwen_reuse.py
python -B -S benchmarks/check_qwen_payback.py
python -B -S benchmarks/check_qwen_recency.py
python -B -S benchmarks/check_qwen_scheduling.py --input benchmarks/qwen-scheduling-matched-m5.json
python -B -S benchmarks/probe_cpu_recheck.py
```

[同进程调度实测](benchmarks/SCHEDULING_VALIDATION.md)共 57 次 Qwen 微调。主对照 4 次自动请求都缺少合格历史，测试脚本采用预设串行方案，最差比最快合格方案多用 69.15% 的时间。固定加压补测时，只有同进程方案积累了合格记录，采用该计划比最快合格对照慢 4.22%。计时来自 dev12 预构建版。修正序列记录的过期处理后，最终代码回放两份归档，所有选择与估时不变。

[连续微调实测](benchmarks/SERIES_VALIDATION.md)核对同一批 8 项任务在两轮四种方案下的训练结果和耗时。64 次微调均达标。同进程逐次加载比逐次启动合计节省 6.57%。缓存后复制基座比同进程逐次加载合计增加 14.84%。本轮比较固定方案，自动调度仍在验证。运行 `python -B -S benchmarks/check_qwen_series.py --compare benchmarks/qwen-series-pilot-m5.json` 可在无模型、无 PyTorch 的环境中复核两轮归档。

[历史不足时的备用分工](benchmarks/FALLBACK_VALIDATION.md)记录八项任务的四种执行方式。48 次同种子质量比较通过。备用和保守路径相对各组最快固定对照的耗时差中位数分别为 +52.25% 和 +32.21%。备用路径两次执行正式计划，一次采用建议，一次由脚本回退。未触发轻载时的并发建议。在解压源码目录运行 `python -B -S benchmarks/check_qwen_fallbacks.py` 复核。用 `python -B -S benchmarks/audit_queue_gaps.py` 查看前两轮每次回退缺少哪些计时。

[不同长度的 Qwen 实验](benchmarks/QUEUE_VALIDATION.md)包含 11 项原定任务和 15 次对照。19 次同种子质量比较全部通过。两组自动路径相对最快固定方案的耗时差中位数为 +8.23%，最差 +14.59%。安装基础包后用 `python benchmarks/check_qwen_queue.py` 复核规划、实际写入、回退及两种计时口径。

[批次间采样实测](benchmarks/BATCH_VALIDATION.md)记录了 12 个种子的 40 次微调。三次中间采样合计 0.399 秒，排除 4 条首尾同档、途中变档的计时，未多保留记录。后四项固定并发共用 42.731 秒，两种自动策略都回退到串行，相对最快固定对照的耗时差中位数分别为 +34.12% 和 +52.27%。用 `python benchmarks/check_qwen_boundaries.py` 复算该组，或用 `python benchmarks/replay_batch_boundaries.py` 查看上轮缺少中间读数时的可能写入范围。

[负载分档实测](benchmarks/LOAD_PROFILES.md)包含 42 次预训练 Qwen 微调和 133 次同种子两两核对。可用 `python benchmarks/check_qwen_profiles.py` 复算。加压和未额外加压时，自动方案相对最快固定对照的耗时差中位数分别为 +14.57% 和 +6.56%，都高于 5% 目标。

[CPU 负载变化实测](benchmarks/LOAD_VALIDATION.md) 包含 17 次 TinyDecoder 训练和 24 次预训练 Qwen LoRA 微调。使用 `python benchmarks/check_cpu_load.py` 和 `python benchmarks/check_qwen_load.py` 复算负载读数、决策和质量，或用 `python benchmarks/check_installation.py` 一并核对安装文件和归档。

[校准复用实测](benchmarks/PROFILE_VALIDATION.md) 对比不试跑、读取原始缓存、复用多次校准与冷启动。安装基础包后可用 `python benchmarks/check_profile_reuse.py` 离线重算。

[历史调度验收](benchmarks/HISTORY_VALIDATION.md) 记录 21 次真实训练及采集成本。安装基础包后用 `python benchmarks/check_qwen_history.py` 离线核对。[Qwen 验收](benchmarks/QWEN_VALIDATION.md) 包含 6 组交错训练、独立复核、中断恢复和导出。可用 `python -B -S benchmarks/check_qwen_results.py` 离线核对随包报告。[自适应调度实测](benchmarks/ADAPTIVE_VALIDATION.md) 收录此前 74 次训练、达标时间、失效案例、Qwen 三种路径的比较与复现命令。[首轮交付验收](benchmarks/DELIVERY_VALIDATION.md) 收录安装矩阵、训练正确性、故障注入和先前对照。各项结果的设备和版本见相应报告。

设备检查与独立续训新增 40 项回归。dev52 两种构建各测试 2,442 项，通用版通过 2,409 项、跳过 33 项，Apple Silicon 原生版通过 2,425 项、跳过 17 项，均无失败。在全新基础环境中安装独立续训补充包内的通用 wheel，核对 51 项文件及三轮 SSH 试验记录。另用本机 LoRA 环境重读原始断点和适配器，重新生成的公开归档与包内结果一致。

加入重连补充脚本后，dev52 两种构建各运行 **2,402 项** Python 回归，含 26 项新增测试。通用版通过 2,369 项、跳过 33 项，Apple Silicon 原生版通过 2,385 项、跳过 17 项，两版均无失败。全新基础环境离线安装补充包中的通用 wheel，43 项文件校验通过，原 SSH 中断和双连接中断的结果均可复算。

首版 dev52 的通用版与 Apple Silicon 原生扩展版各运行 2,376 项 Python 回归。通用版通过 2,343 项、跳过 33 项，原生版通过 2,359 项、跳过 17 项，两版均无失败。两套测试有重合，按构建分别报告。跳过项包括 CUDA、Linux 共享内存和部分可选原生编解码器。

dev51 的通用版和 Apple Silicon 原生扩展版各运行 2236 项 Python 回归。通用版通过 2203 项、跳过 33 项，原生版通过 2219 项、跳过 17 项。两版均无失败，同一测试不重复累计。跳过项涉及 CUDA、Linux 共享内存或可选原生编解码依赖。完整回归在本机运行。通用版随后补测了 M5、M4 两台 Mac 的 Qwen 联训、分工及辅助机缺席。dev50 的两台 Mac 和三机记录单独列出。

双 Mac 调度补充包 `forest-p-0.5.0.dev51-qwen-queue.zip` 含原版通用 wheel、示例、脱敏回执与复核工具。解压后在干净环境离线安装并复核，汇总与实测记录一致。补充包未包含权重、语料和登录资料。本轮针对调度、Qwen 与双机执行运行 310 项回归，全部通过，其中 30 项为新增测试。

Rust 核心默认配置 55 项测试通过，集群 45 项测试通过，含本机回环、工作进程重启与恢复。可在解压目录中运行 `cargo test --locked` 和 `cargo test --locked --manifest-path cluster/Cargo.toml -- --include-ignored --test-threads=1`。后者会在本机临时绑定回环端口。集群测试收到 `expired request` 时请检查各节点时钟。dev14 的回环测试曾在系统时间跳变期间触发过期拒绝，同配置在时钟稳定后通过。

| 使用场景 | 观察结果 | 如何使用 |
| --- | --- | --- |
| [dev53 原控制机续训](benchmarks/RESUME_ROOT.md) | 本机 CPU、MPS 模拟辅助进程退出后均通过整批核对。三组旧双 Mac 断点续训与原控制机历史结果一致，和连续双机训练的最大验证损失差为 6.51 × 10⁻⁷ | 已确认旧进程退出且无 SSH 监督标记时，使用 `resume-root`。[同版物理重测已完成](benchmarks/QWEN_ROOT.md)，dev54 待验 |
| [dev52 独立单机续训](benchmarks/QWEN_ISOLATED.md) | 3 组双连接中断，在重新认证前从第 16 步的独立副本完成训练，最大验证损失差 6.51 × 10⁻⁷。之后原双机均可原样恢复 | 独立分支命令耗时中位数 12.75 秒，含检查与复制 1.30 秒。原任务仍需重连核对，未模拟整机掉电 |
| [dev52 双连接中断后重连](benchmarks/QWEN_RECONNECT.md) | 6 次中断，18 次无法核实退出的重试均被拦下。重连后原双机逐步一致，M5 接管最大验证损失差 6.51 × 10⁻⁷。9 份适配器通过 CPU 和 MPS 重载 | 重连后核对中位数 2.24 秒。含核对的后 16 步双机 20.92 秒、单机 14.26 秒，均不含等待重连和人工操作。未测整机断电 |
| [dev52 双 Mac SSH 接管](benchmarks/QWEN_SSH.md) | 三组都从第 16 步自动接管，退出确认中位数 6.64 秒。最大验证损失差 1.63 × 10⁻⁷。6 份适配器分别在 CPU 和 MPS 重载通过 | 两条独立 SSH 连接，训练连接中断、观察连接存活。中断接管总用时中位数 45.41 秒，完整训练 28.53 秒 |
| [dev51 双 Mac 断点恢复](benchmarks/QWEN_LINK.md) | 3 组双机续训和损坏回退均复现完整对照。12 份适配器重载通过。提前退出等待中位数为 6.70 秒 | 仅断开训练连接。保留 SSH 主连接，接管要显式授权 |
| [冷启动与适配器交付](benchmarks/QWEN_COLD.md) | 四批累计相对最快固定安排差距 0.86%，逐批差距中位数 -0.35%，最差 5.46%。40 份适配器重载后参数与验证损失核对通过 | 额外的 32 次训练仅用于对照。控制端环境准备和独立重载未计入交付时间 |
| [双 Mac 的 Qwen 任务分工](benchmarks/QWEN_MAC_QUEUE.md) | 56 次微调，自动相对各组最快固定方案的耗时差距中位数 0.29%，最差 4.42%。另测 M4 缺席时 M5 完成两份任务 | 限两份独立的 32 步任务，输入已在两台机器上。单个任务的联训收益仍待验证 |
| [Qwen 精简断点恢复](benchmarks/QWEN_RESUME_COST.md) | M5 上配对比较 dev50 与 dev51 预览版。Python 缓存一致的六组中，恢复命令耗时节省中位数 7.43%，最少 1.07%，单轮基座扫描由两遍降到一遍 | 适用于引擎恢复精简断点。训练脚本自身的额外检查仍会执行 |
| [权重导出与重载](benchmarks/validate_export.py) | dev50 比较时序预测、GPT-2 持续训练和恢复后导出的权重与 CPU 推理输出 | 从解压的源码目录运行 `python benchmarks/validate_export.py --device cpu --hf --output exports.json`，离线复核用 `python -B -S benchmarks/validate_export.py --check exports.json` |
| [安装后命令行验收](benchmarks/validate_cli.py) | dev49 在源码树外生成脚本、预览和恢复，分别记录每个进程的总用时 | 自测与外部用户的接入时间分开记录 |
| [从空历史累计计时](benchmarks/SERIES_START.md) | dev48 按两种设备顺序提交相同的变长训练，每条路径单独记录历史 | 四条路径累计差距中位数 +4.87%，最差 +12.16%。仅同机两种合成负载 |
| [同一组种子的调度](benchmarks/SEED_SCHEDULING.md) | dev47 对比 CPU 与 MPS 串行、独立并发、两种联合训练和自动选择。交付包附原始计时和质量检查 | 先看命令总时间，再看整组执行时间。历史收集和依赖准备另计 |
| [从推理上下文启动训练](benchmarks/TRAINING_CONTEXT.md) | 单步 CPU 复现时，修复前报告更新 1 次但权重仍为 0，修复后为预期的 0.5 | 用两步 SGD 检查权重是否到 0.75，核对断点和验证结果 |
| [小型 Transformer 改变设备与试跑预算](benchmarks/OBSERVED_PAYBACK.md) | 修复梯度上下文前的候选源码。同一输入 512 步正反各 6 条路径，验证损失一致。两次合计固定 CPU 最快，复用历史在自动路径中最快。专门收集历史的费用超过复用收益 | 比较固定 CPU 与加速器。已有校准时再评估复用和重测 |
| [数据迁移改变推荐](benchmarks/ROOT_COSTS.md) | 两个逻辑 CPU 主机、三组预设费用、六次实际 SGD 更新作业，三次历史决策依次选择节点 0、1、1 | 仅填未被计时的额外费用。物理双机需要另做端到端测试 |
| [同一次作业的预测误差](benchmarks/EXPLAINED_SELECTION.md) | dev34 候选版 22 次训练。四组 256 步里，零预算相对最快固定对照的耗时差距中位数为 +0.51%，复用为 +6.33%，重测为 +19.43%。最大验证损失差为 4.77×10⁻⁷ | 训练时加 `--explain-selection`，核对实际选择费和训练预测偏差。短作业优先建立零预算对照 |
| [历史校准能否省时](benchmarks/DIRECT_REUSE.md) | dev33 共 24 次训练，4 次请求均未采纳历史。计入独立预览后，512 和 128 步各两组共比零预算多用 0.849 和 0.397 秒。dev32 另补测 4 次，采纳联合后一快一慢 | 正式启动看 `source`。对照总用时，单列收集历史和额外预览的成本 |
| [两种模型宽度与试跑成本](benchmarks/ROBUST_PROBE.md) | 640 步的手动联合分别快 2.027 秒、慢 0.958 秒。宽度 640 的 128 步手动联合两次都慢。四组最大验证损失差为 1.19×10⁻⁷ | 先比较计入试跑的端到端耗时，额外采集历史须单独计费 |
| 启动前检查是否值得试跑 | [16 次预览](benchmarks/PREVIEW.md)的独立命令耗时中位数为 1.093 秒，内部决策计时中位数为 0.006 秒 | 需要解释时查询，正常启动会自行检查 |
| [两轮 128 和 384 步的首次试跑判断](benchmarks/PROBE_HISTORY.md) | 有历史时比六秒空历史共少用 15.20 秒。相对最快固定对照的耗时差中位数 -2.23%，最差 +4.45% | 专门校准的开销还没有收回。短任务先试零秒预算 |
| 三组达到相同验证损失阈值的训练 | 共 21 次，首个达标检查点均为第 48 步。自动选择相对最快固定对照的耗时差中位数 +1.27% | 同时比较首次、复用和强制校准 |
| 此前两组 512 步、用两次 128 步校准选择设备 | 两组均选中 M5＋CPU。整次总耗时 74.47 秒，零预算回退为 78.16 秒，使用第二次原始缓存为 75.34 秒。两次前置校准共 11.89 秒 | 可用 [`--reuse-calibrations`](benchmarks/PROFILE_VALIDATION.md) 复用已有历史。若同时要求缓存与历史一致，使用 [严格选项](DEVICE_SELECTION.md#缓存和历史给出不同建议时) |
| 早期两组 512 步、仅用历史判断校准成本 | 相对最快手动对照的耗时差中位数从 +18.57% 降到 +4.99%。两个新增任务的节省尚未覆盖两次前置校准 | 有现成记录再用，避免单独付费收集 |
| 首轮五组 TinyDecoder 训练，128 至 512 步 | 冷启动相对最快固定对照耗时差中位数 −1.65%，最慢一次多花 20.11%。复用校准时最大差距 2.57% | 单次任务谨慎校准。无试跑预算时用 `--probe-budget-seconds 0` |
| Qwen2.5-0.5B 短文本 LoRA，同机 M5 与 CPU | 单 M5 训练 4 步，基座摘要不变，适配器重载后抽查输出完全一致。六组各 32 步的对照中，同机联合慢于最快单设备 20.73% 至 28.73% | 先测单设备。不要据此推断跨机速度或长程训练质量 |
| [Qwen2.5-0.5B 两台 Mac](benchmarks/QWEN_MACS.md) | 六组 32 步微调的最终验证损失最大差 2.44×10⁻⁷。M5、M4 和双机的外层命令耗时中位数分别为 15.985、14.285、20.409 秒 | M5 训练循环最快，M4 在启动和加载上更省时。按用户等待时间选机，另计输入迁移 |
| 复用 Qwen 实验历史 | 四组相对 M5 串行节省中位数 12.95%，最少 11.98%。两种方法选中相同分工，使用并发历史后完工时间预测绝对误差中位数从 3.74 秒降到 0.38 秒 | 有合格历史再用。不能外推到其他分工、设备或模型 |
| 两项各 32 步的 Qwen 微调 | 三组对照均由分开跑最快。两组留出预测的绝对误差中位数从 3.07 秒降为 0.33 秒，两种方法选择相同 | [核对五种安排与实际重跑](benchmarks/EXPERIMENT_VALIDATION.md) |
| 两项各 32 步的 TinyDecoder 实验 | 两组都由单 M5 串行最快。第一组仅靠孤立耗时预测并行会略快，实际慢约 4.9% | 用实测校验并行争用，保留手动覆盖 |

中断回归使用真实 `torchrun` 和两个工作进程。在测试启动器内将主机全名固定为 `localhost`，隔离系统解析的等待时间。正常训练不修改主机名解析。此测试验证进程回收，无法保证任意网络环境下的启动速度。

### 历史基准

![Apple M5 单卡配对实测。原生 PyTorch 和 forest-p 的稳态吞吐分别为 14,297 和 17,099 token/s。完成 400 步分别用时 95.22 和 88.46 秒。达到验证损失 2.40 分别用时 150.13 和 139.98 秒](assets/readme/m5-training-benchmark.png)

这组历史实测使用 forest-p 0.4.0、Apple M5 单卡和 8 层 TinyDecoder（2,550 万参数）。两组使用同一份 Tiny Shakespeare 数据、FP32、PyTorch 2.15.0、`torch.compile` 和融合 AdamW。柱高为 6 个随机种子的中位数，百分比根据同种子结果配对计算。可用 `benchmarks/train.py compare --workload medium` 在当前环境复测。

早期版本曾实测 Mac＋Ubuntu 和 Mac＋Windows 双机。dev50 已补测 M5 与 M4 两台 Mac 联训，以及加入 Ubuntu CPU 后的[三台实体机联训与恢复](benchmarks/CLUSTER_RECOVERY.md)。Mac＋CUDA 物理双机、同机多张 NVIDIA 卡及厂商方案速度对照待实测。

### 本机微基准

| 场景 | 指标 | 优化前 | 优化后 |
| --- | --- | ---: | ---: |
| `forest-submit --status` 查询含 8 MiB 输入的未提交图 | CLI 端到端耗时中位数 | 3.11 秒 | 79 毫秒 |
| 8 MiB 作业与 2 MiB 检查点，真实工作节点回环传输 | 最长 Tokio 轮询的中位数 | 53.3 毫秒 | 32 微秒 |
| Apple M5，默认 Inductor，单层 BF16 前馈持续触发图中断 | 含 SGD 更新的训练步耗时中位数 | 58 毫秒 | 3.4 毫秒 |

CLI 基准使用同一份图 JSON 交错运行两版，各测 5 次，返回内容一致。分片基准在回环中传输 15 个分片，校验返回的授权和检查点，端到端中位数约为 442 毫秒和 436 毫秒，两组耗时区间有重叠。M5 用例在模型切回可捕获分支后，同一输入于第 13 次更新恢复 Metal。[提交命令](cluster/src/bin/forest-submit.rs) · [分片传输](cluster/src/transport.rs) · [编译回退](python/forest_p/_compiled_ffn.py)
