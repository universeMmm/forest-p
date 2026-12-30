# 多进程断点在原控制机上的恢复验收

当旧训练已经退出、原控制机可容纳完整模型时，`TrainingJob.resume_root()` 和 `forest-p resume-root` 可以从该机已提交的静态多进程断点继续。工作进程只剩原节点 0 的本地第 0 个进程。设备必须与原记录匹配。这个入口不探测其他机器，不自动接管。

先阅读[运行示例与接入条件](../README.md#多机任务缩到原控制机)。只使用可信的脚本和断点。保留旧任务目录及写入锁。遇到 `.forest-p-ssh.json` 时按[原控制器流程](QWEN_RECONNECT.md)处置，即使已重新连接，也不要通过删除标记或复制待确认的目录来绕过检查。

## 哪些结果可以独立核对

| 资料 | 需要的环境 | 可以核对的内容 |
|---|---|---|
| 完整交付包中的 `receipts/resume-root.json` 和配套源码 | Python 标准库 | 记录摘要、脚本摘要、指标与历史对照，无法证明本机设备实际可用 |
| [本机故障演示](../examples/resume_root.py) | 通用 wheel 加 `[torch]` | 真实退出一个辅助进程后，控制机独自恢复、验证、导出与重复启动 |
| [Qwen 配方](../examples/qwen_resume_root.py)与三组已停止的双机对照断点 | 原 M5、匹配的基座与数据、通用 wheel 加 `[lora]` | 从旧断点执行 16 步 LoRA 续训，核对样本、参数和验证损失 |

从 dev54 开始，验收脚本读取同版 setup.py 的版本号并比对安装文件。历史回执使用对应版本的源码复核。完整包解压后，解开其中的 `forest_p-0.5.0.dev54.tar.gz`，在解开的源码目录运行。若自行调整目录结构，请修改相对路径。

```sh
python -IBS benchmarks/validate_resume_root.py --check ../receipts/resume-root.json
```

复算依赖包内的历史归档和脚本，适合核对意外改动。分发包不含原断点、数据、基座或登录配置。

## 重跑本机故障演示

在新的 Python 环境安装通用 wheel。以下命令在独立临时目录执行，输出路径需尚未使用。没有 MPS 时仅指定 `--devices cpu`。

```sh
python -m pip install "../forest_p-0.5.0.dev54-py3-none-any.whl[torch]"
python -IB benchmarks/validate_resume_root.py \
  --wheel ../forest_p-0.5.0.dev54-py3-none-any.whl \
  --devices cpu mps --output local-root.json
python -IBS benchmarks/validate_resume_root.py --check local-root.json
```

两个逻辑节点在同一台机器运行。控制机使用指定设备，辅助进程使用 CPU。辅助进程在第 2 步提交后退出。检查脚本先用错误的主机标识和临时创建的 SSH 标记分别尝试恢复，要求两次都拒绝，不能改写断点或导出文件。临时标记仅用于该自动化测试。

正确恢复从第 3 批开始。五个全局批次各 8 个样本，有效目标数依次是 8、5、0、7、6。第 3 批不得更新优化器或学习率。最终检查根进程和已退出进程累计处理的样本为 32 和 8，4 次 SGD 更新，StepLR 计数 4。用独立 PyTorch 整批参考逐项比较每步损失、最终验证、参数与动量，允许最大绝对误差 0.00002。再次启动已完成的任务应执行 0 步，已提交快照逐字节不变。最后用 `report --verify-export` 检查导出文件。

## 复用 dev52 的真实双 Mac 断点

仅适用于[历史双 Mac 实验](QWEN_ISOLATED.md)中已经结束、无 SSH 监督标记的连续对照。恢复脚本从每组 `reference/checkpoints` 中把第 8 和第 16 步复制到空的临时目录，不会向原目录写入。历史单机后半程的导出目录 `shrink/restart/single/adapter` 只用于对照。三组原始目录、基座和输入需在本地另备。使用 PyTorch 2.15.0、Transformers 4.57.6、PEFT 0.18.1。以下环境变量指向三个目录，`SERIES` 下应包含 `95901`、`95902` 和 `95903`，`FIXTURE` 包含原始 `train.txt` 和 `validation.txt`。

```sh
python -m pip install "../forest_p-0.5.0.dev54-py3-none-any.whl[lora]"
python -IB benchmarks/validate_resume_root.py \
  --wheel ../forest_p-0.5.0.dev54-py3-none-any.whl \
  --devices cpu mps --qwen-series "$SERIES" --model-dir "$MODEL" \
  --fixture "$FIXTURE" --output recovered-series.json
```

要单独保留一份导出，在原控制机准备该种子已停止对照的独立可信副本，含原命名空间及第 8、16 步两份提交。将 `STOPPED_COPY` 指向副本的上层检查点目录。控制机标识使用原记录的小写主机名，若与当前默认值不同，需显式指定原 `--host`。

```sh
export FOREST_QWEN_MODEL="$MODEL" FOREST_QWEN_FIXTURE="$FIXTURE" FOREST_QWEN_SEED=95901
forest-p resume-root examples/qwen_resume_root.py \
  --device mps --checkpoint-dir "$STOPPED_COPY" --checkpoint-interval 8 \
  --omit-frozen --require-check --export-adapter adapter --output qwen-root.json
forest-p report qwen-root.json --verify-export adapter
```

对照使用预训练 Qwen2.5-0.5B 的 Q/V LoRA，秩 8，32 步共 2,978 个训练目标、375 个验证目标。每个种子有两条比较路径。

1. 和同种子 dev52 的原控制机独立续训比较。要求验证损失、冻结基座、逐步损失与分配记录、适配器张量以及导出权重文件摘要一致。配置仅忽略本地基座路径字段 `base_model_name_or_path`。
2. 和不间断的双 Mac 对照比较。允许验证损失绝对差不超过 0.0002。缩减工作进程可能改变浮点求和顺序和随机层轨迹，此门槛只适用于该短程任务。

`elapsed_seconds` 从启动恢复命令计到进程退出，含加载模型、续训、验证和导出，不含原训练、准备副本、安装、外部复核和等待远端确认的时间。每组只跑一次。这些结果用于检查旧断点兼容性，不能估计完整故障恢复时间或跨机器加速。

## dev53 安装后验证结果

使用本机 M5 的 Python 3.13 环境，在源码目录外运行预览版通用 wheel 提供的命令。CPU 和 MPS 均通过本机故障演示、两项拒绝检查、重复启动和导出核验。与整批参考的最大绝对差约为 1.19 × 10⁻⁷，来自动量。以下为使用第 16 步断点副本的本地续训结果。

| 种子 | dev53 验证损失 | 与 dev52 原控制机续训的绝对差 | 与连续双机训练的绝对差 |
|---|---:|---:|---:|
| 95901 | 4.565983154 | 0 | 3.26 × 10⁻⁷ |
| 95902 | 4.568350098 | 0 | 2.44 × 10⁻⁷ |
| 95903 | 4.582112061 | 0 | 6.51 × 10⁻⁷ |

三组均逐项通过上述两条比较。每组控制机累计处理 48 个样本，退出的辅助机处理 16 个。96 个适配器张量共 540,672 个可训练参数。预览测试与其他回归有重叠，计时请参阅完整包中单独执行的最终回执。本轮未在远端部署 dev53，也未验证整机断电、跨平台续训或动态分片。
