# 原辅助机暂时不可达时，如何在 M5 上独立续训

2026-12-29 · forest-p 0.5.0.dev52 · [离线入口](../examples/qwen_offline.py) · [重连原任务](QWEN_RECONNECT.md) · [三组对照](qwen-isolated-dev52.json) · [离线复核工具](check_qwen_isolated.py)

**先决定要保留哪条训练路径。** 如果能连回原辅助机，优先[重新核对旧进程后恢复原任务](QWEN_RECONNECT.md#继续自己的任务)。若等待会耽误交付、原控制机有完整基座和可信断点，可以主动选择把计算分成两条独立路径。在新目录用 M5 独自跑完剩余步骤，旧作业仍处于待核对状态。

开始远程作业前，可在自己的项目根目录运行 `python3 -IBS benchmarks/check_nodes.py`，检查私有清单 `.training/nodes/*/node.json` 中的 SSH 登录和主机名。补充包不含任何实际设备信息。若原任务已中断，未取得登录权限与主机确实不可达需要分别判断。

此操作不需要辅助机地址或凭据，也不要求改动辅助机。它只适用于由 [dev52 双 Mac 示例](../examples/qwen_ssh.py)受监督启动的 Qwen2.5-0.5B Q/V LoRA 固定配方。原控制机负责保存所有断点和导出，辅助机没有原控制机的写入目录。**远端训练可能还在运行。** 两条路径可能重复计算，单机与双机的浮点结果也可能不同。不要自动合并权重、让两份结果写入同一发布目录，或把它们都登记成同一份正式交付。

## 如何判断能否使用

| 现场情况 | 操作 |
|---|---|
| 训练连接中断，独立观察连接仍在 | 已启用受监督接管时，沿用[单次自动接管](QWEN_SSH.md) |
| 两条连接都中断，返回 `observation_pending`，辅助机已可重连 | 提供新的观察连接，核实旧进程后选择原双机恢复或原控制机接管 |
| 两条连接都中断，辅助机暂时不可达，有完整的失败记录和第 8、16 或 24 步断点 | 显式确认远端状态未知，使用本页的独立续训入口 |
| 控制器崩溃只留下 `starting` 或 `watching`、本地进程仍在、原目录丢失、已有部分交付、断点损坏或进度已达 32 步 | 保留现场，核查日志、备份与交付状态。脚本拒绝从这些状态创建分支 |

## 从现有任务创建独立结果

解压 `forest-p-0.5.0.dev52-qwen-isolated.zip`，或使用本轮源码。沿用[原部署步骤](QWEN_SSH.md#在自己的-mac-上运行)中的 `TRAINER`、`MODEL` 和输入。控制机和训练环境要能读取本地 dev52 以及原配方依赖。只使用可信的专用本地目录，保持原路径、隐藏文件、模型、脚本、种子和数据不变。示例中的相对路径从启动旧任务的目录计算。若解压包在另一处，请使用绝对路径指向解压包内的脚本及原任务文件。

```sh
# 97601 与双 Mac 启动示例相同。换成原始种子，输出的父目录必须存在。
"$TRAINER" -IB examples/qwen_offline.py \
  --worker-python "$TRAINER" --model-dir "$MODEL" --fixture .training/fixture \
  --checkpoint-dir .training/one-job --seed 97601 \
  --output .training/independent-run --accept-unknown-peer
```

- 参数 `--accept-unknown-peer` 表示接受原辅助机可能仍在运行和重复计算的风险。缺少该参数时，命令解析立即失败。常规 `qwen_ssh.py --resume --single` 仍要求完成原任务的退出核对。
- 控制器要同时取得原任务目录锁和工作负载的写入锁，并使用信号 0 检查原本地进程组已退出。它核对原故障回执、主机与环境、工作脚本和输入摘要。它会拒绝非规范命名、缺步、重复、内容损坏、工作负载不唯一、已有输出和重叠目录。
- 控制器把已提交的所有完整断点逐份复制到独立目录，核对文件摘要和文件身份。新训练只使用本机的 `FileStore`。训练库核验原控制机、设备、模型结构、优化器和冻结基座。加载失败不会把旧任务标记为已恢复。
- 成功时以 `completed.json` 为准。`branch.json` 记录来源步数、断点摘要、`peer_exit=unknown` 和 `original_status=pending`。`checkpoints/` 保存独立断点，`single/report.json` 记录训练结果，`single/adapter/` 保存 PEFT 适配器。未生成最终成功回执时请保留日志，不要领取部分结果。再次尝试须使用全新目录。
- 重连后先核查原任务及进程状态。若决定使用独立结果，无需再运行原任务。若决定恢复原任务，使用原目录及[重连流程](QWEN_RECONNECT.md#继续自己的任务)。原任务只从它自己的断点继续。脚本不会替用户撤销其中一份结果。

目录锁仅与遵守同一锁约定的本地进程协作。不要移动目录或替换文件，也不要用旧脚本并发写入。此入口没有在控制机损坏、共享文件系统、任意训练脚本或其他操作系统上验证。

## 三组实机结果

使用 M5（16 GB）作为控制机，M4（24 GB）作为辅助机，各用 MPS 与 4 个 CPU 线程。预训练 Qwen2.5-0.5B，Q/V LoRA 秩 8、alpha 16，540,672 个可训练参数。FP32 AdamW 固定学习率 0.0001，批量 2、微批量 1、最大长度 64。Tiny Shakespeare 的 64 条训练样本和 8 条验证样本分别有 2,978 和 375 个有效预测目标。共训练 32 步，每 8 步提交。

每组先后关闭本次测试的两条 SSH 主连接，在重新登录之前运行独立分支。之后重新连接原辅助机，验证原任务仍能从同一个第 16 步断点按双机方式完成。每组也从头运行一次不中断的双机对照，奇数种子先做对照，偶数种子后做。三组合计 12 次训练启动、3 次双连接中断、9 份导出。

| 种子 | 完整双机 32 步（秒） | 本地检查与复制（秒） | 独立续训整条命令（秒） | 重连后原双机续训（秒） | 独立分支验证损失差 |
|---|---:|---:|---:|---:|---:|
| 95901 | 24.380 | 1.299 | 13.098 | 21.265 | 3.255e-7 |
| 95902 | 23.561 | 1.276 | 12.686 | 21.178 | 2.441e-7 |
| 95903 | 26.732 | 1.301 | 12.748 | 20.394 | 6.510e-7 |
| 中位数 | 24.380 | 1.299 | 12.748 | 21.178 | 3.255e-7 |

独立续训计时从启动新命令到进程退出，包含环境与退出核对、复制、训练第 17 至 32 步、验证、导出和复核。本地检查与复制在此时间内。双机续训从控制器取得锁后起算，含重新核对两端旧进程和交付后 16 步结果。完整双机对照从控制器取得锁后起算并执行全部 32 步。三列均不计初始部署、输入准备、人工等待、SSH 认证和独立重载。续训列另排除先前的训练与中断耗时。这些数据不能直接用于估计整程提速。

- 三次缺少显式确认的独立启动都被拒绝。经确认后，独立分支全部成功，旧日志仍为 `pending`。三组原任务各试一次无观察连接的双机和单机恢复、一次带失效观察连接的单机恢复，九次均被拒绝。重新连接时原双机均从第 16 步继续。
- 采集时逐一核对了两份第 8、16 步文件的内容、文件名和独立文件身份。原任务重连后与完整对照在第 16、32 步提交的模型、非持久缓冲区、AdamW 和随机状态摘要一致。逐步损失、验证损失、适配器参数均一致。
- M5 独立分支与完整双机对照的最终适配器参数有差异。逐步损失最大绝对差为 1.526 × 10⁻⁶，验证损失最大绝对差为 6.510 × 10⁻⁷。九份导出均在 M5 上重新加载并核对 375 个验证目标。[CPU 重载](qwen-isolated-cpu.json)最大偏差为 0.0001321615，[MPS 重载](qwen-isolated-mps.json)为 0，容限为 0.0002。
- 本次切断了两条作业专用 SSH 连接。离线命令不接收远端地址，使用本机 `FileStore`，在命令搜索路径首位放置的 `ssh` 检测脚本未被调用。物理网络仍可用。未验证整机掉电、路由中断、远端残留进程持续计算或任意网络流量隔离。真实中断进度均为第 16 步。第 8 和第 24 步的保护逻辑有模拟测试，尚无相应的实机中断对照。

## 仅离线复核归档

在补充包解压目录运行。只复核公开记录时无需训练环境、模型或 SSH。复核工具会校验同种子的完整对照、原任务和独立分支之间的关系，重新计算时间统计、质量偏差和重载结果。公开归档没有原始断点和本机文件标识，实际文件独立性在收集阶段检查，离线复核只验证所附证据的一致性。

```sh
shasum -a 256 -c SHA256SUMS
python3.13 -m venv .verify
.verify/bin/python -m pip install --no-index --no-deps \
  dist/0.5.0.dev52/forest_p-0.5.0.dev52-py3-none-any.whl
.verify/bin/python -IB benchmarks/check_qwen_isolated.py --check-sources \
  --reload benchmarks/qwen-isolated-cpu.json --reload benchmarks/qwen-isolated-mps.json
```

## 在两台 Mac 上重做实验

按[双机部署步骤](QWEN_SSH.md#在自己的-mac-上运行)准备原环境、文件和 SSH 配置。[试验脚本](run_qwen_isolated.py)只关闭自己启动的两条专用 SSH 主连接。每组随后建立一条新连接恢复原任务。仅在测试环境使用，默认训练转发端口为 29603，每组使用新目录，可能需要分别认证。实际遇到辅助机不可达时只用本页开头的离线入口。

```sh
for seed in 95901 95902 95903; do
  "$TRAINER" -IB benchmarks/run_qwen_isolated.py --worker-python "$TRAINER" \
    --model-dir "$MODEL" --fixture .training/fixture --host "$PEER" \
    --ssh-config "$SSH_CONFIG" --seed "$seed" --output ".training/isolated/$seed" || break
done

for device in cpu mps; do
  "$TRAINER" -IB benchmarks/reload_qwen_link.py --reconnect --root .training/isolated \
    --device "$device" --model-dir "$MODEL" --fixture .training/fixture \
    --output ".training/isolated-$device.json" || break
done

"$TRAINER" -IB benchmarks/check_qwen_isolated.py --collect .training/isolated \
  --output .training/isolated-results.json --check-sources \
  --reload .training/isolated-cpu.json --reload .training/isolated-mps.json
```

重载工具的 `--reconnect` 表示三份导出的目录布局。本轮独立分支保存在 `shrink/restart`，原作业保存在 `same`。收集会加载本地 PyTorch 断点，务必使用可信原件。不要分享连接配置、私有日志、原始目录或模型缓存。
