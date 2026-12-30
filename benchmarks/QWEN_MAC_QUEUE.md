# 两台 Mac 同时做两份 Qwen 微调

2026-12-25 · forest-p 0.5.0.dev51 · [双任务示例](../examples/qwen_mac_queue.py) · [训练记录](qwen-mac-queue-dev51.json) · [离线复核](check_qwen_mac_queue.py)

**有两个独立种子、两端已有相同输入时，建议每台 Mac 跑一个。** 四组新种子中，固定分工都比另外三种固定安排更快。按历史选择也四次采用了分工，全部完成的时间中位数为 14.254 秒，相对各组最快单机串行节省 47.95%，相对依次联训节省 62.74%。按每组分别计算后取中位数。单个种子的联训加速仍未得到证明。

## 两个任务全部完成的时间

每组包含同样两个随机种子，单位为秒。M5、M4 各列表示在对应单机上依次运行。联训列表示两台机器一起训练第一个种子，再一起训练第二个。分工列表示 M5 训练第一个、M4 同时训练第二个。差距为 `100 × (自动时间 / 当组最快固定安排时间 − 1)`，正值表示更慢。

| 阶段 | 种子 | M5 | M4 | 联训 | 分工 | 自动 | 差距 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 历史 | 95301、95302 | 28.029 | 28.259 | 39.325 | 14.134 | — | — |
| 历史 | 95303、95304 | 28.297 | 28.365 | 38.789 | 14.287 | — | — |
| 留出 | 95305、95306 | 27.472 | 28.374 | 37.151 | 14.245 | 14.214 | -0.22% |
| 留出 | 95307、95308 | 27.300 | 28.472 | 39.425 | 14.180 | 14.294 | +0.81% |
| 留出 | 95309、95310 | 28.913 | 28.403 | 41.217 | 14.478 | 14.191 | -1.98% |
| 留出 | 95311、95312 | 28.756 | 28.479 | 38.760 | 14.367 | 15.002 | +4.42% |
| 留出中位数 | | 28.114 | 28.438 | 39.092 | 14.306 | 14.254 | +0.29% |

- **与手动分工的差距**中位数 +0.29%，最差 +4.42%。四次调度读取相同的历史，预计用时均为 14.195 秒。调度器选中了本组最快的分工方式，实耗仍随启动和机器状态波动。手动分工相对最快单机节省 48.59%。用时接近时没有依据认为自动模式能跑得更快。
- **采集成本**为前两轮八次固定安排的总耗时 219.486 秒。假设它们全部是额外开销，换成自动分工后每批相对当组最快单机平均省 13.488 秒，按此速度需要约 17 批才能抵消。该估算排除模型部署和预检，未实跑这么多批次。如果本就知道要分工，可以直接指定。
- **减少历史的离线回放**仅保留两次真实分工记录，合计 28.421 秒。一次记录时并发证据不足，自动模式仍用本机。第二次后可复用该安排。这条回放缺少单机对照，不能据此判断分工一定更快。未把它当成新的实机加速样本。
- **辅助机缺席的额外实测**在全部对照后关闭 SSH 主连接，复用前两轮历史，再跑 95305 和 95306。两份均在 M5 串行完成，用时 29.017 秒，与同种子对照通过相同质量检查。这两次微调单列，未计入表格。只验证了启动前缺席。

## 质量和计时边界

M5 16 GB、M4 24 GB，各用 MPS 和 4 个 CPU 线程。Qwen2.5-0.5B，FP32 AdamW，学习率 0.0001，Q/V LoRA 秩 8、alpha 16，训练参数 540,672 个。每次训练 32 步，全局批量 2，微批 1，最大长度 64。Tiny Shakespeare 的 64 段训练文本与 8 段验证文本共提供 2,978 和 375 个有效目标。

主表共 28 次请求、56 次微调。每个种子分别检查所有重复的初始适配器、冻结基座、样本分片和有效目标数，联合训练还检查两端的最终适配器摘要。每次验证损失都下降。训练前验证损失组内最大差为 0，逐步训练损失和最终验证损失的最大差分别为 2.62×10⁻⁶、9.36×10⁻⁷，均小于 0.0002。没有检验长程收敛或模型的通用能力。

先跑 M5、M4、联训和分工，再反转一次。只用这两轮创建历史。四个留出轮用新种子，顺序在“自动、M5、M4、联训、分工”与反序间交替。每次自动模式使用同一份历史的独立副本，其他对照各用空目录。自动分工时两份任务在控制端记录的时间重叠至少 13.747 秒。

从已启动的控制进程提交一批任务开始，计入连接可用性检查、计划、训练解释器启动、SSH 转发和撤销、模型装载、校验、训练、验证、工作进程退出、回执处理及历史写入。排除安装、输入分发、SSH 主连接建立、控制进程首次启动与环境检查、双机预检、历史副本准备及最终汇总。每个任务独立启动进程，没有比较常驻服务或同进程连续微调。四组数据仅来自同一对主机连续运行，未覆盖新网络、CUDA 或其他模型。

## 调度如何使用历史

[双任务入口](../examples/qwen_mac_queue.py)通过安装包中的 `ExperimentHistory.run` 收集指定分工的实际时间，通过 `plan` 比较合格安排，真正执行时用 `execute` 重新校验计划。任务名为 `first` 和 `second`，分别使用相邻种子。`a` 代表 M5，`b` 代表 M4。没有可用历史时，自动模式在 M5 串行，不会自行启动整套对照。

- 复用同时执行的两份工作，需要同一分工有两次近期、稳定、质量合格且确实重叠的记录。单机实耗不能推断并发收益。历史默认有效一小时。手动模式可以直接用 `local`、`remote`、`joint` 和 `split`。
- 本例只检查已认证的 SSH 主连接。主连接缺席时，自动模式只考虑 M5，显式要求 M4 的命令失败。训练中失联、模型不一致或工作进程失败会报错，不会自动换机重跑。在线预览无法保证下一刻的远程进程仍可用。
- 本地历史按脚本、语料、版本、解释器和模型路径、SSH 配置内容与 `--revision` 隔离。机器、网络、系统负载或缓存状态明显变化时，主动换 `--revision`。没有自动辨别同一别名背后的主机更换，也没有开启负载分档。实际执行前会核对工作进程环境，训练后核对固定基座和输入。
- 这是固定任务的对照工具。它保留训练和验证记录，未导出适配器。更换模型或自己的语料时需重新定义质量条件和历史标识。每次单独运行脚本会额外启动控制器并核对环境。

## 离线核对

在本轮源码或补充包根目录运行。仅需要 Python、SQLite 和通用 wheel，不需要 MPS、模型或 SSH。补充包包含 wheel，不包含模型和语料。

```sh
python -m venv .queue-controller
. .queue-controller/bin/activate
python -m pip install --no-index --no-deps dist/0.5.0.dev51/forest_p-0.5.0.dev51-py3-none-any.whl
python -IB benchmarks/check_qwen_mac_queue.py --check-sources
```

[复核器](check_qwen_mac_queue.py)在临时目录中用 dev51 的历史写入逻辑重放前两轮，再用原调度器复算留出轮的候选时间、样本量与最终计划。它核对每份回执的种子、任务分配、实际重叠、单步损失和聚合差距。发布前先核对两台机器的摘要，再用固定代号替代，去掉私有环境标识、计划签章、SSH 设置与路径。归档只能复核记录内部的一致性，不能单独证明真实设备身份或运行次序。

本轮报告的 `same_driver=false` 表示实测与复核时的入口文件不同。实测启动后，示例增加了控制脚本摘要记录，区分跨机串行和并发，并把重叠检查扩展到自动分工。两个版本的摘要均已记录。`--check-sources` 检查随包入口、未改动的工作脚本和相关控制模块。原始调度器和工作进程未更改。复核器独立检查实际执行时间线。后续源码更改时可去掉该选项，只核对归档。

## 在两台 Mac 上复现

1. 两个工作环境使用 Python 3.13.14、同一通用 wheel 和 PyTorch 2.15.0、Transformers 4.57.6、PEFT 0.18.1、safetensors 0.8.0。本轮 M4 单独安装 dev51 并复用已有依赖。在两端准备相同的 [Qwen2.5-0.5B 基座和分词器](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987)，保留许可证。未量化的 `model.safetensors` 为 988,097,824 字节，SHA-256 为 `88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342`。
2. 在控制端生成固定语料。第一条命令仅在本地缺文件时联网获取 Tiny Shakespeare 并核对摘要。第二条命令要求新目录。

```sh
python -BS benchmarks/train.py prepare --data .training/tiny-shakespeare.txt
python -BS benchmarks/run_qwen_trials.py --prepare-only --corpus .training/tiny-shakespeare.txt --output .training/qwen-fixture
```

3. M4 上使用 `~/.forest-p/dev51/venv/bin/python` 和 `~/.forest-p/dev51/qwen/model`。在 `~/.forest-p/dev51/qwen/t1/` 下按原层级放置 `examples/finetune_qwen.py` 和 `benchmarks/` 内的 `__init__.py`、`qwen_cluster.py`、`_payload_meter.py`、`qwen_phases.py`、`qwen_weights.py`，把生成的两个文本文件放进 `t1/fixture/`。两机需要不同的主机名。本例不会分发文件。M4 单机报告也会保存在 `t1/`。
4. 在 M5 中设置 `MODEL`、`WORKER_PYTHON`、`SSH_CONFIG`、`SSH_SOCKET` 和 `PEER`，依次指向模型目录、训练解释器、可信配置、已认证主连接套接字和配置中的 M4 别名。联训需要允许回环反向转发，端口 29597 应空闲。工作进程使用本地文件，SSH 主连接结束后不会尝试重新登录。

```sh
run_qwen_queue() {
  python -IB examples/qwen_mac_queue.py --model-dir "$MODEL" --fixture .training/qwen-fixture \
    --worker-python "$WORKER_PYTHON" --ssh-config "$SSH_CONFIG" --socket "$SSH_SOCKET" \
    --host "$PEER" "$@"
}

# 只看计划。没有历史时选择本机。
run_qwen_queue --history .training/queue-history --plan-only

# 两批本就需要的工作可以显式分工，下一批再预览。
run_qwen_queue --mode split --first-seed 96101 --history .training/queue-history --output .training/jobs-1
run_qwen_queue --mode split --first-seed 96103 --history .training/queue-history --output .training/jobs-2
run_qwen_queue --history .training/queue-history --plan-only
run_qwen_queue --mode auto --first-seed 96105 --history .training/queue-history --output .training/jobs-3
```

以下命令单独重跑完整研究，会执行 56 次微调并在新目录保存私有回执。再次运行须换目录。每轮都会核对同种子的训练质量。两轮历史和四轮留出相互隔离。

```sh
run_qwen_queue --mode study --output .training/queue-study
python -IB benchmarks/check_qwen_mac_queue.py --collect .training/queue-study \
  --output .training/queue-replay.json --check-sources
run_qwen_queue --history .training/queue-study/prior --plan-only
```

额外验证辅助机缺席时，在控制端正常关闭本次使用的 SSH 主连接，保留配置文件。下面的历史目录和输出路径均应为新路径。在一小时有效期内执行。

```sh
cp -R .training/queue-study/prior .training/queue-absence-history
run_qwen_queue --mode auto --first-seed 95305 --history .training/queue-absence-history \
  --output .training/queue-absence
python -IB benchmarks/check_qwen_mac_queue.py --collect .training/queue-study \
  --absence .training/queue-absence --output .training/queue-with-absence.json --check-sources
```

缺席对照使用第一个留出种子对。若改变了全组起始种子，则对应增加 4。
