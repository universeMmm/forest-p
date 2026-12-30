# 两条 SSH 连接都中断后如何恢复 Qwen 微调

2026-12-29 · forest-p 0.5.0.dev52 补充包 · [执行入口](../examples/qwen_ssh.py) · [原版环境准备](QWEN_SSH.md) · [实机记录](qwen-reconnect-dev52.json) · [复核工具](check_qwen_reconnect.py)

**先保留原断点和失败输出目录。** 当训练连接和观察连接都中断，控制端无法判断辅助机上是否还有旧进程在训练。新版示例会停止自动接管，保留待核对记录。即使以后只想在 M5 上继续，也需要先连回原 M4 核对退出情况。确认两端旧进程组都消失后，由操作者选择原双机恢复或原控制机独自完成。

**如果辅助机暂时不可达，且能接受重复计算**，本轮源码和独立续训补充包提供[在新目录创建单机训练分支](QWEN_ISOLATED.md)的入口。它不会核销旧日志或恢复原作业。旧重连补充包的原地恢复流程仍需先连回辅助机。

本页适用于当前源码和 `forest-p-0.5.0.dev52-qwen-reconnect.zip`。补充包沿用 dev52 通用 wheel，更新了双 Mac 控制脚本和复核工具。旧版 dev52 压缩包和已安装的训练库不会自行获得这项示例功能。使用新脚本启动受监督任务才有跨进程的待核对记录。

## 只验证公开记录

在补充包解压目录运行以下命令。基础环境无需安装 PyTorch、模型或 SSH 服务。复核工具检查三组试验、断点状态摘要、拒绝重试的结果和每份重载记录。要重新计算模型损失，需要自己的基座和实际导出文件，见文末。

```sh
shasum -a 256 -c SHA256SUMS
WHEEL=dist/0.5.0.dev52/forest_p-0.5.0.dev52-py3-none-any.whl
python3.13 -m venv .verify
.verify/bin/python -m pip install --no-index --no-deps "$WHEEL"
.verify/bin/python -IB benchmarks/check_qwen_reconnect.py --check-sources \
  --reload benchmarks/qwen-reconnect-cpu.json --reload benchmarks/qwen-reconnect-mps.json
.verify/bin/python -IB benchmarks/check_qwen_ssh.py --check-sources
```

第一份记录核对当前测量脚本。第二份对应仅训练连接断开的首轮试验。控制器和入口已改动，首轮复核使用 `benchmarks/fixtures/` 中当时的两份文本快照对照摘要，其余测量脚本仍与当前文件对照。校验和只能发现内容变化，使用前仍需确认文件来源可信。

## 继续自己的任务

按[双 Mac 准备步骤](QWEN_SSH.md#在自己的-mac-上运行)配置环境、分词器、模型和输入。在补充包中把该页的 `WHEEL` 换成上文路径。按[启动示例](QWEN_SSH.md#开启一次有条件的自动接管)定义 `qwen_job`，指定两条独立的 SSH 主连接并用 `--takeover-on-disconnect --observer-socket "$WATCH"` 启动。每次只操作这个任务的专用连接。

1. 若看到退出码 `3` 和标准错误中的 `observation_pending`，先保留整个检查点目录及隐藏文件、原输出目录和日志。查阅 `pair/command.json`。`groups_gone=false` 表示尚无退出证明。缺少完整故障记录时，需要人工核查两端。
2. 等原辅助机可访问后，使用原 SSH 配置、经核对的主机密钥和一个全新的套接字。保留原种子、训练配方、主机、模型和输入，另选空闲端口或沿用空闲的原端口，使用尚不存在的输出目录。
3. 下面两种恢复方式只选一种。默认以新连接先核对再训练。若要为恢复后的双机任务重新启用自动接管，需另开一条到同一台辅助机的专用训练连接，重新传入 `--takeover-on-disconnect`，保持训练和观察套接字独立。

```sh
WATCH_NEW="$SOCKETS/new-watch"
ssh -F "$SSH_CONFIG" -o StrictHostKeyChecking=yes -M -S "$WATCH_NEW" -fN "$PEER"
TRAIN="$WATCH_NEW"

# 方案一，原双机继续
qwen_job --resume --observer-socket "$WATCH_NEW" --output .training/restart-pair

# 方案二，仅原控制机继续。选择此项时跳过上一条 qwen_job 命令
# qwen_job --resume --single --observer-socket "$WATCH_NEW" --output .training/restart-local
```

核对通过后，新输出目录中会有 `rechecked.json`。最终以 `completed.json` 中的 `phase` 定位相应的 `pair/adapter` 或 `single/adapter` 及同级的 `report.json`。只在任务结束且该连接不再使用时，用 `ssh -F "$SSH_CONFIG" -S "$WATCH_NEW" -O exit "$PEER"` 关闭这条专用连接。已缩机的任务不可原地扩回双机。

## 控制器会检查什么

- 原控制机锁定任务目录。受监督任务在原断点目录内原子更新 `.forest-p-ssh.json`。待核对记录包含本地路径、进程组号、目录标识、种子以及主机与环境、检查点清单的摘要。保留在可信的私有本地文件系统，不要上传此文件。
- 状态为 `pending` 时，两种恢复都需要重连。脚本复查原主机、训练库、依赖、工作脚本和输入，使用信号 0 查询旧进程组是否存在。不会向记录中的进程组发送结束指令。连接丢失、指向别的主机、查询失败或进程组仍在，都会阻止恢复。普通双机重启请像上例一样复用刚核对的连接。
- 复核前后检查是否已有部分交付，以及记录的断点步数、大小和内容摘要是否变化。训练库再检查工作负载、拓扑和恢复状态。通过退出核对后状态变为 `verified`，不再保留旧进程组号。这个标记只说明退出核对完成，训练成功仍以最终回执为准。
- 只剩 `starting`、`watching` 或日志损坏时，控制器无法重建完整的退出证据。保留现场，人工核查两台机器和可信备份。不要删除隐藏文件、重命名断点、移动目录、切换旧版脚本或绕过控制器。无日志的旧任务沿用原有行为。进程组号复用可能使恢复延后。此机制假定主机和目录可信，不覆盖进程脱离原组、整机掉电、控制器崩溃后的自动修复或辅助机长期不可达时的强制接管。

## 三组真机对照

M5（16 GB）与 M4（24 GB）各用 MPS 和 4 个 CPU 线程。两端已部署 dev52，运行前比对了实际安装的 Python 模块、工作脚本和输入摘要。预训练 Qwen2.5-0.5B，Q/V LoRA 秩 8、alpha 16，共 96 个张量、540,672 个可训练参数。FP32 AdamW，固定学习率 0.0001。全局批量 2、微批量 1、最大长度 64。Tiny Shakespeare 训练 64 行、验证 8 行，分别有 2,978 和 375 个有效预测目标。训练 32 步，每 8 步提交一次。

每个种子轮换三种试验的先后顺序。一次完整双机对照，另两次分别从头训练到第 16 步提交后关闭两条专用 SSH 主连接，再重连执行双机或单机恢复。合计 15 次训练启动，6 次双连接中断，9 份可用导出。

**六次中断均只保留第 8、16 步的完整断点。** 没有成功报告、适配器或自动接管。每次在新进程里分别试了不带观察连接的双机恢复、单机接管，以及带失效观察连接的单机接管。18 次都返回码 3，未创建新输出目录，检查点清单和待核对记录均未变化。

从请求关闭连接到控制机的两个启动命令退出，中位数为 6.341 秒。到观察失败、进入待核对状态的记录时间为 6.352 秒（最慢 6.431 秒）。此时仍无法确认远端进程组已退出。重新认证后，六次核对原主机和进程状态的耗时中位数为 **2.238 秒**，最慢 2.533 秒。

| 种子 | 完整双机 32 步（秒） | 双机续训，含核对（秒） | M5 接管，含核对（秒） | 双机验证损失差 | M5 验证损失差 |
|---|---:|---:|---:|---:|---:|
| 95802 | 24.971 | 20.920 | 13.392 | 0 | 6.510e-7 |
| 95803 | 21.911 | 20.418 | 14.262 | 0 | 1.221e-7 |
| 95804 | 23.179 | 20.925 | 14.276 | 0 | 4.069e-7 |
| 中位数 | 23.179 | 20.920 | 14.262 | 0 | 4.069e-7 |

恢复列从重新执行控制器并取得目录锁起计，包含重连后的退出核对、工作环境检查、进程启动、第 17 至 32 步训练、验证、导出和结果核对。未计中断前训练、故障等待、被拒绝的重试、SSH 重新认证和人工操作。完整双机列覆盖第 1 至 32 步。所有列均排除预部署、制备输入和独立重载。不能用表中两种训练长度推算提速或从断线到交付的总时长。

- 六次故障作业的第 16 步均与同种子完整对照的模型、非持久缓冲区、AdamW 和随机状态摘要一致。恢复只追加 16 步，未重复已完成的样本。
- 原双机继续的三次训练，最终上述状态、逐步损失、验证损失和适配器参数都与完整对照一致。M5 单机接管改变了计算分配，三个种子的最终适配器均与对照有差异。逐步损失最大绝对差为 2.087 × 10⁻⁶，验证损失最大绝对差为 6.510 × 10⁻⁷。
- 在原 M5 上用[重载工具](reload_qwen_link.py)将九份适配器分别装回冻结基座，核对参数和 375 个验证目标。[CPU 记录](qwen-reconnect-cpu.json)最大验证损失差为 0.000131185，[MPS 记录](qwen-reconnect-mps.json)为 0，均在 0.0002 容限内。

本轮主动关闭的是作业专用的两条 SSH 主连接，物理网络仍可用，原主机能重新认证。没有测量断电、断网后长时间无法重连、跨系统恢复和长训练质量。三组短程结果只覆盖这一配方。

## 在两台 Mac 上重做中断测试

按上文完成两机部署后，使用新目录运行[故障脚本](run_qwen_reconnect.py)。脚本为每个种子先后建立五条专用 SSH 主连接，可能需要在终端分别认证。它在第 16 步提交后请求关闭自己创建的两条主连接，默认使用回环转发端口 29602。只在专用测试环境运行。收集会读取 PyTorch 断点，只使用自己信任的原始实验目录。

```sh
for seed in 95802 95803 95804; do
  "$TRAINER" -IB benchmarks/run_qwen_reconnect.py --worker-python "$TRAINER" \
    --model-dir "$MODEL" --fixture .training/fixture --host "$PEER" \
    --ssh-config "$SSH_CONFIG" --seed "$seed" --output ".training/reconnect/$seed" || break
done

"$TRAINER" -IB benchmarks/check_qwen_reconnect.py --collect .training/reconnect \
  --check-sources --output .training/reconnect-results.json
for device in cpu mps; do
  "$TRAINER" -IB benchmarks/reload_qwen_link.py --reconnect --root .training/reconnect \
    --device "$device" --model-dir "$MODEL" --fixture .training/fixture \
    --output ".training/reloaded-$device.json" || break
done
"$TRAINER" -IB benchmarks/check_qwen_reconnect.py --input .training/reconnect-results.json \
  --check-sources --reload .training/reloaded-cpu.json --reload .training/reloaded-mps.json
```

公开包仅含脚本、通用 wheel 和去除机器标识后的记录。训练环境、SSH 凭据、模型、输入、私有状态、原始断点及九份适配器都保留在包外。
