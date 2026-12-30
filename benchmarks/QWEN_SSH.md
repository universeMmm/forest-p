# 双 Mac 训练连接丢失后的 Qwen 接管

2026-12-29 · forest-p 0.5.0.dev52 · [运行示例](../examples/qwen_ssh.py) · [三组实测](qwen-ssh-dev52.json) · [复核工具](check_qwen_ssh.py)

**新版补充。** 当前源码和 dev52 重连补充包新增[两条 SSH 连接同时中断后的恢复流程](QWEN_RECONNECT.md)。受监督任务返回 `observation_pending` 时，保留断点和原输出目录，重新认证后提供 `--observer-socket`。仅用 `--resume --single` 无法跳过这一步。若辅助机暂时不可达，可查看[独立续训的适用条件](QWEN_ISOLATED.md)。下文数字来自原版控制器。复核首轮数字时，工具核对两份原始脚本快照。

**适用范围**　两台互信的 Mac 联合训练，原控制机有本地断点和完整模型，训练用的 SSH 主连接中断，独立的观察连接仍能正常访问辅助机。在这种情况下，示例可以按事先授权选择单机重启一次。两条连接都断开、辅助机关机或网络分区时，不会据此认定旧作业已退出。

## 两层写入保护

1. **训练库。** `TrainingJob` 在协调进程读取和写入断点前，锁住当前 `Checkpoints` 的工作负载子目录，直到本次验证和清理结束。辅助进程不写入断点。相同目录、相同 `workload` 的第二个写入者会收到 `Checkpoint writer already active`。不同任务可以并行，断点文件格式保持不变。自动选机的只读预览不能预留写入权。
2. **双 Mac 示例。** 控制器要求一个任务专用目录。它在双机启动前锁住父目录，持续到本次接管和结果核验结束。新任务不能复用已有训练状态，恢复只允许一个原始工作负载。用全新的输出目录区分每次尝试。只有新示例遵循控制器锁，不要在同一任务上混用其他启动器。

使用可信、本地且支持硬链接的文件系统。macOS 在目录上使用 `flock`，Linux 和 Windows 的实际行为需要在目标环境复测。旧版写入者不会协作。不要在运行中替换目录、套接字或工作负载标识。进程崩溃后，继承同一文件描述符的子进程可能暂时持锁，先确认它们退出。

[本机进程竞争验收](validate_checkpoint_writer.py)使用安装的 dev52 和 PyTorch 2.15.0。CPU 和 MPS 都在写入第 3 步、更新第 4 步后暂停。第二个进程尝试从同一目录恢复，均被拒绝。测试终止自己启动的写入者后，确认原断点字节不变，再执行第 4 至第 6 步。对照从头训练，第 3、6 步的模型、AdamW、StepLR、随机状态及损失全部一致。该配方与下面的 Qwen 短文本配方分开验收。

```sh
# 从解压的源码目录运行，需已安装 dev52 和 PyTorch。输出文件必须不存在。
python -IB benchmarks/validate_checkpoint_writer.py --device cpu --output writer-cpu.json
python -IB benchmarks/validate_checkpoint_writer.py --device mps --output writer-mps.json
# 仅离线复算公开的双机记录时，安装 dev52 基础 wheel 即可。
python -IB benchmarks/check_qwen_ssh.py --check-sources
```

[CPU 与 MPS 验收记录](checkpoint-writer-dev52.json)包括步数、状态对照范围和实际损失。

## 接管前的检查

- 用户显式开启 `--takeover-on-disconnect`。两条 SSH 主连接使用不同的本地套接字。控制器核对套接字的设备号、inode 和状态变更时间。启动前核对目标主机、实际安装模块、工作进程依赖版本、脚本和输入摘要。进程组标识带有本次启动的随机前缀，观察连接须先证实该进程组存在。
- 训练用的 SSH 客户端返回 255，且原套接字消失。控制器等待一秒，如果自己启动的协调进程仍在运行，就向它发送一次终止信号。由训练启动器处理子进程清理。观察端只查询指定进程组是否存在，不终止远端进程。
- 需要两端启动器均以非零状态退出、原控制机进程组已消失、观察连接确认为原主机且原辅助进程组已消失。套接字替换、观察失败、旧进程长期未退出、已有部分发布或缺少完好断点，都会阻止自动接管。启动单机训练时，库再次验证任务、基座、拓扑和恢复状态。示例仅支持原控制机继续，不迁移协调服务。
- 该机制只针对两端配合的本地启动器。观察和训练连接可能共用同一物理网络，使用两个套接字不能保证发生网络故障后还可观测。没有验证整机掉电、长时间分区、辅助机热加入、控制机迁移或外部进程脱离原进程组的情况。

## 三组实机结果

M5（16 GB）和 M4（24 GB）各使用 MPS 和 4 个 CPU 线程。Qwen2.5-0.5B，Q/V LoRA 秩 8、alpha 16，540,672 个可训练参数。FP32 AdamW，固定学习率 0.0001。全局批量 2、微批量 1、最大长度 64。Tiny Shakespeare 的 64 条训练文本对应 2,978 个有效目标，8 条验证文本对应 375 个有效目标。共训练 32 步，每 8 步提交一次。每个种子有一次完整双机对照，另一次双机训练在第 16 步提交后被中断，随后由 M5 自动接管。奇数种子先测中断，偶数种子先测对照。

| 种子 | 不间断双机（秒） | 含中断和自动接管（秒） | 中断至确认退出（秒） | 接管训练（秒） | 验证损失绝对差 |
|---|---:|---:|---:|---:|---:|
| 95701 | 28.534 | 46.166 | 6.577 | 15.890 | 4.069e-8 |
| 95702 | 29.524 | 45.300 | 6.635 | 15.984 | 8.138e-8 |
| 95703 | 28.232 | 45.408 | 6.694 | 15.397 | 1.628e-7 |

完整对照的端到端耗时中位数为 **28.53 秒**，中断后自动接管的中位数为 **45.41 秒**。表中前两列时间包含环境核对、启动工作进程、反向转发、训练、验证、导出和结果核验，排除预部署、建立 SSH 主连接、制备输入和事后独立复核。退出确认从请求关闭专用主连接起算，到确认两端旧进程组都消失为止，中位数 6.64 秒，最慢 6.69 秒。接管训练单独计入一次新的工作进程启动、余下训练、验证、导出与进程退出。分段计时未覆盖所有准备与检查时间。没有测量人手恢复时长，无法量化相对手动操作的节省。

每次故障都只留下第 8 和第 16 步完整断点，未发布成功报告或适配器。中断与对照在第 16 步的模型、非持久缓冲区、AdamW 及随机状态摘要相同。自动恢复只新增 16 次更新，保留 M4 在前半程处理的 16 条样本。三组最大逐步损失差为 2.488e-6，最大验证损失差为 1.628e-7，均小于 0.0002。缩机后最终适配器与完整双机对照的字节不同。对六份适配器，先核对文件及配置摘要，再在 M5 上分别用 MPS 和 CPU 独立重载。使用[已有重载工具](reload_qwen_link.py)的完整对照和缩机两个分支，核对冻结权重、96 个可训练张量和 375 个验证目标。相对各自训练报告，MPS 最大验证损失差为 0，CPU 为 0.000130819。完整包 `VALIDATION.json` 中的 `recovery.reload` 收录十二次重载结果。重载不计入表内耗时。

双机实测使用 dev52 预览 wheel。控制器的第一次对照使用 95601 至 95603，后续补充专用目录锁、套接字身份与进程组标识检查，并改用短路径创建临时套接字。表内只统计修订后使用新种子的三组对照。完整版交付包的 `VALIDATION.json` 记录预览和交付 wheel 摘要以及引擎代码核对结果。

## 在自己的 Mac 上运行

在解压后的源码目录执行。两台机器各自能容纳完整的 FP32 模型，使用可信数据和本地检查点盘，主机名互异。实测为 Python 3.13.14、PyTorch 2.15.0、Transformers 4.57.6、PEFT 0.18.1、safetensors 0.8.0。下面的 `WHEEL` 指向本轮通用包。在两端创建独立环境，示例规定辅助机的路径为 `~/.forest-p/dev52/venv`，首次安装依赖可能需要联网。

```sh
WHEEL="../forest_p-0.5.0.dev52-py3-none-any.whl"
# 使用重连补充包时改用包内路径
if [ -f dist/0.5.0.dev52/forest_p-0.5.0.dev52-py3-none-any.whl ]; then
  WHEEL=dist/0.5.0.dev52/forest_p-0.5.0.dev52-py3-none-any.whl
fi
python3.13 -m venv "$HOME/.forest-p/dev52/venv"
TRAINER="$HOME/.forest-p/dev52/venv/bin/python"
"$TRAINER" -m pip install "${WHEEL}[lora]" torch==2.15.0 transformers==4.57.6 peft==0.18.1 safetensors==0.8.0
```

环境就绪后，在控制端设置 `MODEL` 为本地[公开 Qwen2.5-0.5B 基座与分词器目录](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987)。两端使用同一份未量化的权重和许可证。准备输入的第一条命令仅在文件缺失时下载 Tiny Shakespeare 并验证摘要，第二条命令需要新目录。

```sh
"$TRAINER" -BS benchmarks/train.py prepare --data .training/tiny-shakespeare.txt
"$TRAINER" -BS benchmarks/run_qwen_trials.py --prepare-only --corpus .training/tiny-shakespeare.txt --output .training/fixture
```

辅助机的 `~/.forest-p/dev52/qwen/model` 放基座和分词器。把以下文件按原有相对路径放入辅助机的 `~/.forest-p/dev52/qwen/t1`。两个文本从刚生成的 `.training/fixture` 取用。控制器核验文件与安装的引擎源码摘要，不代为上传。

```text
fixture/train.txt
fixture/validation.txt
examples/finetune_qwen.py
benchmarks/__init__.py
benchmarks/_payload_meter.py
benchmarks/qwen_cluster.py
benchmarks/qwen_phases.py
benchmarks/qwen_weights.py
```

### 开启一次有条件的自动接管

在控制机上设置 `SSH_CONFIG` 和 `PEER`，分别指向可信 SSH 配置和辅助机别名。事先核实主机密钥，使用未被其他作业占用的端口和新的私有套接字目录。默认端口为 29598，只经回环地址反向转发训练流量。以下示例在同一个终端运行，两个连接分别认证。只有训练连接已经消失且观察连接仍能核对辅助进程组时，才允许自动接管。

```sh
SOCKETS=$(mktemp -d /tmp/forest-mac.XXXXXXXX)
TRAIN="$SOCKETS/train"
WATCH="$SOCKETS/watch"
ssh -F "$SSH_CONFIG" -o StrictHostKeyChecking=yes -M -S "$TRAIN" -fN "$PEER"
ssh -F "$SSH_CONFIG" -o StrictHostKeyChecking=yes -M -S "$WATCH" -fN "$PEER"

qwen_job() {
  "$TRAINER" -IB examples/qwen_ssh.py --worker-python "$TRAINER" \
    --model-dir "$MODEL" --fixture .training/fixture --host "$PEER" \
    --ssh-config "$SSH_CONFIG" --socket "$TRAIN" --checkpoint-dir .training/one-job \
    --seed 97601 "$@"
}
qwen_job --takeover-on-disconnect --observer-socket "$WATCH" --output .training/start
```

成功后，以 `completed.json` 指定的 `phase` 查找 `pair/adapter` 或 `single/adapter`，同级有 `report.json`。没有成功回执时，保留日志及原始断点。若自动接管没有完成，先核对日志和已提交步数。若无待核对记录，确认旧进程已经结束且有完整断点后，可以显式选择一种恢复路径，保持种子、基座、主机和配置不变。完成 32 步后无需再次恢复。

```sh
# 原双机继续，需要有效的训练连接。
qwen_job --resume --output .training/again
# 或仅由原控制机继续。已经缩机的任务始终使用此方式。
qwen_job --resume --single --output .training/local
```

没有待核对记录时，手动单机模式仍按函数传入连接参数，但不会连接辅助机。不能原地扩回双机。用完后只关闭为本次作业创建且仍在使用的主连接。

```sh
for socket in "$TRAIN" "$WATCH"; do
  if [ -S "$socket" ]; then ssh -F "$SSH_CONFIG" -S "$socket" -O exit "$PEER"; fi
done
```

### 重跑中断对照

使用单独建立的观察连接 `WATCH`。每组另开一条专用训练连接，认证可能提示输入密码。故障脚本在第 16 步提交后只向自己启动的 SSH 主进程发送终止请求。观察连接也承载不中断的对照作业。只在测试环境使用，给每轮分配空目录。

```sh
for seed in 95701 95702 95703; do
  "$TRAINER" -IB benchmarks/run_qwen_ssh.py --worker-python "$TRAINER" \
    --model-dir "$MODEL" --fixture .training/fixture --host "$PEER" \
    --ssh-config "$SSH_CONFIG" --socket "$WATCH" --seed "$seed" \
    --output ".training/ssh-check/$seed" || break
done
"$TRAINER" -IB benchmarks/check_qwen_ssh.py --collect .training/ssh-check \
  --check-sources --output .training/ssh-results.json
```

采集器针对本轮固定配方、版本、退出码与提交位置，会从可信本地检查点读取实际状态并核验适配器。耗时随机器和网络变化。只在本机保留原始目录，里面有主机摘要、日志和训练状态。公开归档用固定代号代替主机摘要，不携带连接凭据、模型或原始断点。离线复核只能验证所给证据的一致性，不能独立证明物理主机身份或复现时序。
