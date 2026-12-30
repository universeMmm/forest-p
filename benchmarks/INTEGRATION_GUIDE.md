# 用自己的训练脚本核对 forest-p

适合已经有 PyTorch 训练脚本、准备接入 `TrainingJob` 的使用者。先用两三个批次验证小规模任务，再决定是否试跑多个设备。下面的检查都可以在本机完成，无需提交数据、模型和日志。

## 用安装后的命令测试自己的脚本

参照[首次安装](../README.md#第一次运行)创建新环境。先用 `forest-p doctor --train` 核对内置 Transformer，再用 `forest-p init my_job.py` 生成可编辑的回归示例。只在信任脚本和快照来源时运行。包括 `plan` 在内，命令会执行模块顶层代码，并调用 `make_job()`。工厂只返回训练配置，将模型构建、数据读取和外部副作用留在合适的回调中。不要在模块导入时启动训练。

1. 把生成脚本的模型、优化器、数据、损失和验证函数换成自己的实现。先保留原有训练循环作为独立参考。不要沿用示例的线性回归对照去核对另一种模型。
2. 修改 `compare(result, job)`，返回含 `quality_ok=True` 和检查指标的字典。建议同时验证下文的数值对照与业务质量要求。检查失败请抛出异常或返回 `quality_ok=False`。验证值和指标可含零维标量张量，需能转换成有限 JSON。没有核对函数时命令仍可训练，`--require-check` 可以禁止未核对的执行。
3. 用同一份脚本预览、训练和恢复。首轮优先固定设备。换数据、数据顺序、外部配置或导入代码后更新 `--workload`，从新目录开始。训练结束后才调用核对函数，失败时已经提交的快照可能仍存在。先诊断失败，确认质量之后再复用。

```sh
forest-p plan my_job.py --device cpu --steps 2 --workload demo-v1
forest-p train my_job.py --device cpu --steps 2 --workload demo-v1 --checkpoint-dir ./my-run --require-check
forest-p resume my_job.py --steps 4 --workload demo-v1 --checkpoint-dir ./my-run --require-check --output my-result.json
forest-p report my-result.json
```

`report` 不执行原脚本。成功输出只表示该条记录与保存时的摘要和基本结构一致。检查 `quality_ok` 和自己的指标。不要把整个报告直接对外分享，验证值、脚本内容摘要及自定义指标可能含有私有信息。

## 在源码目录外复现命令行验收

用当前环境安装同版通用 wheel 的 `[hf]` 依赖，在解压的源码目录运行以下命令。若只安装了 `[torch]`，省略 `--hf`。设备可替换为 `mps` 或 `cuda:0`，每次使用新文件名。

```sh
python benchmarks/validate_cli.py --device cpu --hf --output trial.json
python -B -S benchmarks/validate_cli.py --check trial.json
```

[验收程序](validate_cli.py)在临时目录中调用同一 Python 环境的已安装命令。测试生成脚本、时序预测及可选的带掩码 GPT-2。两份外部示例分别预览、训练两步、恢复到第四步并复读结果。每条命令从创建子进程之前计时到退出，包括导入、设备初始化、训练、参考核对和输出。`summary.first_training_s` 是版本查询与自检的总时间。安装、复制脚本和事后复核另计。离线复核需要原版示例源码，不需安装 PyTorch。它核对保存的记录，不重新训练。

这些脚本使用合成输入。评估独立用户体验时，请另记从开始安装到自己的模型首次通过质量检查的总时间，包含下载、修改和排错。

## 先区分安装问题与脚本迁移问题

在解压后的源码目录，使用同一个 Python 环境执行。

```sh
python -m pip install ".[torch]"
python -B benchmarks/check_installation.py --skip-replay
python -B examples/compare_training.py --model transformer
```

需要 Transformers 时，可安装 `.[hf]` 并运行 `python -B examples/compare_training.py --model bert`。两个例子均在 CPU 上对照独立的 PyTorch 整批与同一初始化的微批训练。BERT 的第二批忽略一条标签。输出应当包含 `quality_ok=true` 和两次优化器更新。示例通过只表明相应的安装和示例链路可用。

## 把已有脚本作为参考

1. 选出能在单机上复现的两个小批次和一份验证集，固定行号、分词、padding、数据增强和样本顺序。使用 FP32 开始核对，关闭 dropout 等会随分片改变随机序列的操作。
2. 保留训练前初值的独立副本。PyTorch 的 `state_dict()` 可能与原模型共享张量，保存初值时可用 `copy.deepcopy(model.state_dict())`。两个模型分别加载同一初值，分别创建优化器和调度器。
3. 用原脚本完成两个整批更新，记录每步更新前的平均损失、有效计数、最后一次更新后的验证指标。保留最终模型和优化器。不要让两边共用同一个数据迭代器。
4. 依照[示例](../examples/compare_training.py)接入模型工厂、优化器工厂、按步和区间读取数据的回调、损失与验证函数。让一次微批切分包含尾批，这样能检查不同分片大小下的权重。先调用 `job.run(device="cpu")` 或原脚本使用的同一设备。
5. 用下方接口核对。需要恢复训练时，另外比较相同数据游标处连续运行与中断恢复后的结果。一次核对不会自动运行第二个任务或改变计划。

```python
from forest_p.validation import check_training

# result 是 job.run 返回的主节点结果。其余变量来自原训练脚本。
summary = check_training(
    result,
    reference_model=original_model,
    reference_optimizer=original_optimizer,
    losses=original_mean_losses,
    validation=original_validation,
)
print(summary)
```

按有效 token 或标签数归一化时，传入 `valid_tokens=original_counts`。一整个训练步都被掩码时，该步计数填 0，平均损失填 `None`。该步不更新优化器。使用调度器时另传 `reference_scheduler=original_scheduler`。若原脚本返回多个验证指标，选取一个同定义的有限实数作为对照。

## 差异排查

| 失败位置 | 优先核对 |
| --- | --- |
| 第一步损失 | 同一初始化、样本顺序、位置编码、标签移位和掩码 |
| 第一次更新后才出现差异 | 微批损失分母、梯度累积、学习率、权重衰减和优化器更新顺序 |
| valid_tokens 或更新次数 | 是否只统计有效标签，全掩码时是否跳过优化器与调度器 |
| 模型状态或参数组 | 共享权重、冻结参数、组内顺序、动量、缓冲区和浮点类型 |
| 验证指标 | 相同验证输入、评估模式和指标分母 |
| 只有并发时失败 | 进程是否隔离，模型、优化器、默认随机数和数据游标是否共享 |

`check_training` 在 CPU 上逐项比较稠密状态，额外内存与当前比较的张量有关。先选小配置和短序列。它不验证原脚本自身的任务定义，也不能证明换硬件后的吞吐或泛化质量。单独保留业务质量阈值，未达到阈值时不要将该次计时标成合格记录。

## 记录接入成本

这是一份可选的本地记录模板。统计实际接入体验时，每位使用者独立记录一份。自动化示例和原项目开发人员的运行记录与外部使用者结果分开。

| 项目 | 本人记录 |
| --- | --- |
| 环境和任务 | 操作系统、设备、Python、torch、forest-p 版本及任务类型 |
| 首次安装耗时 | 从运行安装命令到可导入包。单列下载与等待时间 |
| 首次正确结果总耗时 | 从开始安装到自有模型首次通过对照和业务质量标准，包含排错时间 |
| 原脚本改动 | 修改了哪些工厂、数据读取、损失或训练循环，改动行数 |
| 故障与恢复 | 第一个卡住的位置、错误类别、解决方式或仍未解决的原因 |
| 第二项实验 | 哪些代码与计时可以直接复用，额外提交了几次任务，额外耗时多少 |
| 质量与限制 | 预设容差、最大差异、验证指标是否达标、未覆盖项 |

失败或未完成时保留已经投入的时间，并记录停止的位置。模板不需要账号、主机名、绝对路径、原始样本或权重。是否分享任何记录由使用者自行决定。
