# dev53 在两台 Mac 上恢复 Qwen LoRA

**对这份任务，M4 能重新上线时，保留双机可以复现连续训练的状态。允许极小的数值差异时，原 M5 单机完成剩余 16 步更快。** 该结论来自三组固定短任务。使用者仍需确认旧进程退出，并选择恢复方式。

## 固定条件与结果

两台实体 Mac 分别为 M5 控制机和 M4 辅助机，均使用 MPS，PyTorch 各用 4 个 CPU 线程。双方安装同一份 dev53 通用 wheel。所有原始输入、权重、日志和断点留在各自的可信环境，公开记录中的主机标识已替换为固定别名。

- 预训练 Qwen2.5-0.5B，FP32，AdamW，学习率 0.0001，注意力 Q/V 的 LoRA 秩 8，alpha 16，共 540,672 个可训练参数。每台机器都需容纳完整模型。
- Tiny Shakespeare 的 64 条训练文本和 8 条验证文本。长度上限 64，全局批量 2，微批量 1。32 步共计 2,978 个有效训练目标和 375 个验证目标。每 8 步提交一次精简断点，省略冻结基座。
- 三组新种子各从头跑一次连续双机对照和一个独立的同种子故障作业。第 2 组把连续对照安排在最后。观察到第 16 步的提交后等待至少 0.45 秒，关闭该作业经本地转发的 TCPStore 数据流，保留 SSH 主连接。辅助机返回明确的错误退出码后等待 1 秒，若控制端仍在等候，仅向本轮启动的本地训练进程请求退出。
- 两端进程组均已退出且辅助机身份复核通过，才会从故障作业的第 8、16 步建立两个独立副本。`same` 用 M5 和 M4 按原拓扑继续，`shrink` 在 M5 调用已安装包的 `resume-root` 继续。第 2 组先执行单机恢复。整个实验共一次预检和 12 次作业启动，产出 9 份适配器。

以下均以秒计。最后一列比较单机续训与同种子的连续双机验证损失。双机重启的对应差值均为 0。

| 种子 | 连续双机 32 步 | 中断到命令退出 | 进程组复核 | 双机续训 16 步 | M5 续训 16 步 | 单机节省 | 验证损失绝对差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 96001 | 21.048 | 6.643 | 0.072 | 15.898 | 10.007 | 37.06% | 2.03 × 10⁻⁷ |
| 96002 | 19.943 | 6.507 | 0.067 | 16.853 | 11.193 | 33.59% | 3.26 × 10⁻⁷ |
| 96003 | 19.946 | 6.678 | 0.090 | 16.188 | 10.826 | 33.12% | 1.63 × 10⁻⁷ |

**计时口径。** 从断流到观察到辅助机报错退出的中位数为 0.319 秒，已包含在中断到命令退出的 6.643 秒中。之后核对两端进程组，中位数 0.072 秒。每份副本准备约 0.012～0.018 秒，单独记录。恢复命令从启动进程前计到进程和本次转发结束，包含加载、续训、验证、提交和导出。排除安装、初次 SSH 登录、公共预检、准备副本与事后重载。两种恢复方式的中位数分别为 16.188 和 10.826 秒。逐种子计算 `(双机续训耗时 − 单机续训耗时) / 双机续训耗时`，再取中位数得到 **33.59%**，最少节省 33.12%。逐组节省时间的中位数为 5.660 秒。

若按单条路径累计中断后各阶段的计时，先将每组的命令退出、进程组核对、准备该副本、该分支恢复四项相加，再对三组取中位数，双机约 22.97 秒，单机约 17.61 秒。这是分段相加的估算，两个分支各自执行时不包含另一路的排队时间，也不含操作员介入、复核间隙和重载。连续双机 32 步仅用于质量对照。

**正确性。** 双机重启逐步损失、样本分配、模型、非持久缓冲区、AdamW 状态、两端随机状态、验证损失和导出权重都与连续双机一致。单机续训保留原前缀，M5 累计处理 48 条、M4 处理 16 条。改变求和顺序后，三组单机适配器张量摘要均与连续双机不同。逐步损失最大绝对差为 2.24 × 10⁻⁶，验证损失最大绝对差为 3.26 × 10⁻⁷，均低于原门槛 0.0002。逐张量核对 96 个导出权重与最终断点。九份导出分别在 M5 的 CPU 和 MPS 重载，相对各自训练验证损失的最大绝对差分别为 0.000132121 和 0。

**适用范围。** 这次只断开训练数据流，未模拟 SSH 主连接丢失、辅助机断电、网络长期不可达或 CUDA。每个种子每种方式只跑一次，物理机器、设备顺序与静态分片固定。没有验证通用自动接管或其他任务的性能收益。受 SSH 控制器监督的任务仍须由原控制器核实，不要删除 `.forest-p-ssh.json` 或绕过未解决的退出检查。

## 离线复核

使用当前项目根目录或解压后的 `forest-p-0.5.0.dev53-qwen-root.zip` 根目录。这个补充包保留原 dev53 wheel，新增脚本和回执单独交付。原 dev53 完整包只记录当时的本机验收。下列复核只需 Python 3.10 以上标准库，不连接远端。

```sh
python -IBS benchmarks/check_qwen_root.py --check-sources \
  --wheel dist/0.5.0.dev53/forest_p-0.5.0.dev53-py3-none-any.whl \
  --reload benchmarks/qwen-root-cpu.json --reload benchmarks/qwen-root-mps.json
```

输出中 `wheel_verified`、`sources_checked` 应为 `true`。`trials` 应有三个种子，`reloads` 的两个设备各有 9 份记录。可直接查阅[训练、故障、断点及计时](qwen-root-dev53.json)、[CPU 重载](qwen-root-cpu.json)和 [MPS 重载](qwen-root-mps.json)。离线校验能核对摘要、报告内部一致性和验收指标，不能独立证明物理机器的身份。

## 重新实测

[控制器](run_qwen_root.py)只在新目录运行这份固定配方。请在可信机器和专用 SSH 会话上执行，目录、基座和脚本由操作者事先准备。程序不会替你复制模型、安装包或建立认证。以下命令按 macOS 的 shell 编写。

1. 两端安装相同版本。实测使用 Python 3.13.14。控制机可用解压目录下的新虚拟环境，辅助机使用 `~/.forest-p/dev53/venv`。从已有环境复用依赖时，请确保加载的 `forest_p` 在新环境内。若目录已使用，请先核对现有内容。

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install "./dist/0.5.0.dev53/forest_p-0.5.0.dev53-py3-none-any.whl[lora]" \
  torch==2.15.0 transformers==4.57.6 peft==0.18.1 safetensors==0.8.0
```

2. 两端各备一份[相同版本的公开 Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987)和分词器，保留许可证。模型文件 `model.safetensors` 为 988,097,824 字节。以本地完整 Tiny Shakespeare 文本生成固定输入。没有文本时，`prepare` 会联网获取公开语料并校验。

```sh
python -BS benchmarks/train.py prepare --data .training/tiny-shakespeare.txt
python -BS benchmarks/run_qwen_trials.py --prepare-only \
  --corpus .training/tiny-shakespeare.txt --output .training/qwen-root-fixture
```

3. M4 使用以下目录结构。`model` 和 `fixture` 可指向该机已核对的公开文件。其余六个脚本按原相对路径从本补充包准备。启动器会核对两台机器上实际导入的模块与 wheel、脚本摘要、数据摘要、主机区分以及依赖版本。

```text
~/.forest-p/dev53/
  venv/bin/python
  qwen/model/
  qwen/t1/fixture/train.txt
  qwen/t1/fixture/validation.txt
  qwen/t1/benchmarks/__init__.py
  qwen/t1/benchmarks/_payload_meter.py
  qwen/t1/benchmarks/qwen_cluster.py
  qwen/t1/benchmarks/qwen_phases.py
  qwen/t1/benchmarks/qwen_weights.py
  qwen/t1/examples/finetune_qwen.py
```

4. 在 M5 使用已核实主机密钥的 SSH 配置与独立主连接。下列变量分别表示 SSH 配置文件、该机别名、专用连接套接字和本地基座目录。登记过的项目在开始时先运行 `python3 -IBS benchmarks/check_nodes.py`。未登记的新环境要自行验证 SSH 连接。使用两端都空闲的回环端口，输出目录须不存在。

```sh
export CFG=/path/to/ssh.conf PEER=training-mac SOCKET=/path/to/dedicated.sock
export MODEL=/path/to/qwen-base
export FIXTURE="$PWD/.training/qwen-root-fixture" SERIES="$PWD/.training/new-root-study"
export WHEEL="$PWD/dist/0.5.0.dev53/forest_p-0.5.0.dev53-py3-none-any.whl"
python -IBu benchmarks/run_qwen_root.py --host "$PEER" --ssh-config "$CFG" \
  --socket "$SOCKET" --port 29653 --worker-python "$PWD/.venv/bin/python" \
  --wheel "$WHEEL" --model-dir "$MODEL" --fixture "$FIXTURE" --output "$SERIES"
```

本机和远端进程组核对通过后才建立恢复分支。若检查失败，保留故障目录和日志，先人工确认两端状态，勿直接复用旧输出目录。测试结束后关闭本次专用连接。

5. 在 M5 重读本地可信断点，生成全新的记录，复核实际导出的适配器。回执含硬件、模型和文件摘要以及训练指标，分享前请自行核对。压缩包不含模型、原始训练数据、断点、设备登记或登录资料。

```sh
python -IB benchmarks/check_qwen_root.py --collect "$SERIES" --check-sources \
  --wheel "$WHEEL" --output root-study.json
for device in cpu mps
do
  python -IB benchmarks/reload_qwen_root.py --series "$SERIES" --model-dir "$MODEL" \
    --fixture "$FIXTURE" --device "$device" --output "root-$device.json"
done
python -IBS benchmarks/check_qwen_root.py --archive root-study.json --check-sources \
  --wheel "$WHEEL" --reload root-cpu.json --reload root-mps.json
```
