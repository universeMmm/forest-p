# 双 Mac 的 Qwen LoRA 断点恢复

2026-12-25 · forest-p 0.5.0.dev51 · [执行入口](../examples/qwen_recover.py) · [实测记录](qwen-link-dev51.json) · [离线复核](check_qwen_link.py)

**在这两台 Mac 上，训练连接中断后可以从已提交的步骤继续。** 三个种子各跑一次完整双机训练作为对照。第 16 步存盘后断开训练连接，两机重启后都精确复现了对照结果。保留原 M5 单独完成后半程时，验证损失最大偏差为 1.63 × 10⁻⁷。恢复需要手动启动，示例不会在故障后自行接管。

## 如何选择恢复方式

| 出现的情况 | 操作 | 三个种子的实测结果 |
|---|---|---|
| 两台 Mac 都可用 | 原顺序加 `--resume` | 从 16 继续 16 步。每步损失、验证损失、导出的适配器、模型与优化器状态、随机状态均与完整训练一致 |
| 只想用原 M5 继续 | 明确加 `--resume --single --allow-shrink` | 从 16 继续 16 步。保留 M4 已处理的 16 条样本记录。最终适配器与双机对照的字节不同，最大逐步损失差约为 2.21 × 10⁻⁶ |
| 从双机切为单机但未同意缩机 | `--resume --single` | 拒绝拓扑变化。未改写检查点，未发布报告或适配器 |
| 最新一份检查点损坏 | 保留较早的完整检查点，用原拓扑加 `--resume` | 只在副本中将第 16 步文件截短至 128 字节。回退到第 8 步，再执行 24 步，最终损失轨迹和导出结果与对照相同 |
| 已经完成目标步数 | 对已完成的单机分支再次恢复 | 新增优化器更新数为 0，没有新检查点。验收时关闭了这次重复导出 |

[本地状态核验](qwen_link_state.py)从可信的原始文件读取已提交状态。同拓扑恢复时，逐项核对了 LoRA 权重、非持久缓冲区、AdamW 的 96 组步数及一阶与二阶矩，以及各端 Python、NumPy、PyTorch CPU 和 MPS 的随机状态。每份精简检查点约 6.83 MB，省略了冻结权重。恢复仍需原始基座。该配方采用固定学习率，未测试学习率调度器。

[独立重载](reload_qwen_link.py)在 M5 上逐一载入完整对照、双机恢复、单机接管和损坏回退共 12 份适配器，重新检查冻结基座、适配器和验证损失。与各自训练报告的最大验证损失差为 0。另三份提前退出后的单机接管结果与已重载的同种子单机接管结果逐字节一致。

## 辅助机明确报错后要等多久

默认路径中，M4 已报告 `DistNetworkError`，M5 仍先后等待梯度和确认消息，两次等待各触发 20 秒超时。给示例增加 `--stop-on-peer-failure` 后，收到辅助进程的 1 至 254 退出码，控制端再等 1 秒。如果自己启动的 M5 协调进程仍在运行，只向它发送一次 `SIGTERM`。正常退出、SSH 返回 255、进程被信号中断或无法确定远端状态时，沿用原有超时。两轮都使用同一个 dev51 wheel，默认行为保持不变。

| 种子 | 默认退出（秒） | 提前退出（秒） | 缩短（秒） | 提前退出后单机续训（秒） | 单机接管相对双机的验证损失绝对差 |
|---|---:|---:|---:|---:|---:|
| 95501 | 45.383 | 6.695 | 38.688 | 10.723 | 4.07 × 10⁻⁸ |
| 95502 | 45.585 | 6.587 | 38.998 | 10.091 | 1.63 × 10⁻⁷ |
| 95503 | 45.400 | 6.736 | 38.664 | 9.890 | 1.22 × 10⁻⁷ |

**退出等待的中位数从 45.400 秒降至 6.695 秒。** 按每个种子分别计算节省比例，再取中位数为 85.25%。起点为本次训练连接断开，终点为两个工作进程退出且转发清理完毕。两种模式下，六次故障都只留下第 8 和第 16 步的有效检查点，均未发布成功报告或适配器。提前退出时 M5 和 M4 的退出码分别为 -15 和 1。表中续训另行计时，未包含人工确认和重启前的等待。该比例只衡量故障退出等待时间。

## 实验条件与局限

- M5（16 GB）协调，M4（24 GB）辅助，两端使用 MPS 和 4 个 CPU 线程。Qwen2.5-0.5B 在 Q、V 上添加秩 8、alpha 16 的 LoRA，共 540,672 个可训练参数。FP32 AdamW，学习率 0.0001。全局批量 2，单次微批量 1，最大长度 64。Tiny Shakespeare 的 64 条训练和 8 条验证文本分别有 2,978 与 375 个有效预测目标。共 32 步，每 8 步提交一次。缩机损失容差为 0.0002。
- [故障注入](qwen_link.py)仅切断本次训练的 TCPStore 连接。控制端观察到第 16 步提交后再等 0.45 秒才断开。SSH 主连接保持可用，机器没有关机。尚未覆盖整机断电、SSH 本身失联、长时间网络分区、CUDA 或跨系统故障。样本只有三组，不能据此推断长期可靠性或训练吞吐增益。
- 共 27 次作业启动，另有一次公共预检。第一和第三组按完整对照、中断、拒绝未授权缩机、同拓扑恢复、单机接管、重复恢复、损坏回退执行。第二组把完整对照放到最后并提前单机接管。之后按相同种子各追加一次提前退出和一次单机接管。各恢复分支使用独立副本。
- 完整对照、同拓扑恢复、单机接管、重复恢复和损坏回退的单次耗时中位数分别为 19.988、15.877、10.189、6.862 和 17.750 秒。包含工作进程启停、训练、验证、按需导出和反向转发建立与撤销。排除预部署、已有 SSH 主连接的建立、公共预检、复制断点和独立核验。各分支执行步数不同，不宜据此比较训练速度。
- 基线完成后才给示例控制器增加可选的提前退出逻辑，因此归档复核显示 `same_controller=false`。旧控制器的 SHA-256 为 `dd819c38ecddc38fbb5b8582e286fcf5dbb379b282d4bc3e347e6e82c30769bb`。复核器允许该历史摘要，核对其余共同源码，并用 `--check-sources` 核对当前控制器、训练脚本及实测工具。用随包示例重跑两轮时，控制器版本相同，由参数决定是否提前退出。

## 在自己的两台 Mac 上使用

这是固定 Qwen2.5-0.5B 短文本配方的示例。控制端使用 M5 和已有 SSH 主连接，辅助机为 M4。两端都需要能容纳完整的 FP32 模型。机器、系统主机名、设备顺序、数据、种子、训练环境和冻结基座在恢复时保持一致。训练使用可信的私有目录，控制端是唯一的检查点写入者。

1. 在补充包或本轮源码根目录用 Python 3.13 建立控制环境。仅复核归档不需要模型、SSH 或 PyTorch。

```sh
python -m venv .controller
. .controller/bin/activate
python -m pip install --no-index --no-deps dist/0.5.0.dev51/forest_p-0.5.0.dev51-py3-none-any.whl
python -IB benchmarks/check_qwen_link.py --check-sources
```

2. 两端工作环境使用同一通用 wheel。实测为 Python 3.13.14、PyTorch 2.15.0、Transformers 4.57.6、PEFT 0.18.1、safetensors 0.8.0。各自准备[公开基座与分词器](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987)，保留许可证。使用完整的未量化 `model.safetensors`，共 988,097,824 字节。M5 的 `MODEL` 指向本地模型目录，`WORKER_PYTHON` 指向安装了 LoRA 依赖的训练解释器。M4 使用 `~/.forest-p/dev51/venv/bin/python` 和 `~/.forest-p/dev51/qwen/model`。
3. 在 M5 准备固定文本。仅在原文缺失时，第一条命令联网下载 Tiny Shakespeare 并核对摘要。第二条命令要求新目录。

```sh
python -BS benchmarks/train.py prepare --data .training/tiny-shakespeare.txt
python -BS benchmarks/run_qwen_trials.py --prepare-only --corpus .training/tiny-shakespeare.txt --output .training/qwen-fixture
```

4. M4 的 `~/.forest-p/dev51/qwen/t1/` 下放置相同的 `fixture/train.txt`、`fixture/validation.txt`、`examples/finetune_qwen.py` 和 `benchmarks/` 中的 `__init__.py`、`_payload_meter.py`、`qwen_cluster.py`、`qwen_phases.py`、`qwen_weights.py`。控制器不会自动传送这些文件。
5. 在 M5 设置 `SSH_CONFIG`、`SSH_SOCKET`、`PEER`，分别代表受信任的 SSH 配置、已认证的主连接套接字和配置中的辅助机别名。开启回环反向转发，端口 29598 应空闲。训练中断后先确认旧进程已退出，同一检查点目录只允许一个训练作业写入。

```sh
recover_qwen() {
  python -IB examples/qwen_recover.py --model-dir "$MODEL" --fixture .training/qwen-fixture \
    --worker-python "$WORKER_PYTHON" --ssh-config "$SSH_CONFIG" --socket "$SSH_SOCKET" \
    --host "$PEER" --seed 96501 --checkpoint-dir .training/recovery-checkpoints "$@"
}

# 新任务，启用已确认的辅助进程失败后提前退出。
recover_qwen --stop-on-peer-failure --output .training/launch-1
```

如果任务失败且已有完整断点，保留原目录和种子，选择一个恢复方式并指定新的输出目录。没有完整断点时，恢复会失败。已完成的 32 步目标再次恢复只做结果核验与导出。`--resume` 不会自动增加训练步数。

```sh
# 两机仍可用，保持原拓扑。
recover_qwen --resume --stop-on-peer-failure --output .training/launch-2

# 或显式让原始 M5 单机接管，训练剩余步数。
recover_qwen --resume --single --allow-shrink --output .training/takeover
```

仅用 `--resume --allow-shrink` 时，控制端先检查主连接，仍可连接就保持双机。已经缩机后，后续继续指定 `--single`。示例不支持从单机断点直接扩回双机。`--output` 内会写入训练报告、单次执行回执和本次导出的 PEFT 适配器。继续训练需要原始基座和训练检查点。保留日志及检查点时应注意它们包含主机和训练信息。

## 重跑故障对照

以下命令只用于实机验收。训练通信通过 SSH 隧道，故障由 M5 关闭本次作业使用的临时回环连接触发，不修改系统网络设置。脚本在新的实验目录运行。损坏测试只截短新副本，保留第 8 步和第 16 步原件。三个种子默认从 95501 开始。两套运行均需同一对设备，相同参数和不同输出目录。

```sh
run_link_check() {
  script="$1"
  shift
  python -IB "benchmarks/$script" --model-dir "$MODEL" --fixture .training/qwen-fixture \
    --worker-python "$WORKER_PYTHON" --ssh-config "$SSH_CONFIG" --socket "$SSH_SOCKET" \
    --host "$PEER" "$@"
}

run_link_check run_qwen_link.py --output .training/link-baseline
run_link_check run_qwen_peer_exit.py --output .training/link-supervised

for seed in 95501 95502 95503; do
  trial=".training/link-baseline/$seed"
  "$WORKER_PYTHON" -IB benchmarks/qwen_link_state.py --root "$trial" --output "$trial/state.json"
done
"$WORKER_PYTHON" -IB benchmarks/reload_qwen_link.py --root .training/link-baseline \
  --model-dir "$MODEL" --fixture .training/qwen-fixture --device mps --output .training/link-reload.json
python -IB benchmarks/check_qwen_link.py --collect .training/link-baseline \
  --supervised .training/link-supervised --reload .training/link-reload.json \
  --output .training/link-results.json --check-sources
```

[断点核验](qwen_link_state.py)只读取受信任的本地检查点，并对模型、非持久缓冲区、优化器和随机状态计算内容摘要。归档保留这些摘要、每步损失和任务回执。主机名摘要在核对后换为两个固定代号。原始检查点、适配器、日志、主机和登录资料不随补充包分发。离线复核可以发现结果间的矛盾，不能单靠归档证明设备身份或实时时序。
