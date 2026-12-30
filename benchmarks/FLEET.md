# 三台主机做一个训练任务，还是各跑一个实验

2026-12-25 · forest-p 0.5.0.dev50 通用 wheel。用[时序预测 Transformer](../examples/forecast.py)做了 106 次提交、216 次完整训练，共 8,532 次正式更新。额外的候选试跑单独计时。**这类小模型优先直接启动单机。有可复用的历史时，先选主机再启动训练。** 三个独立实验适合比较并行与单进程连续训练，两者的差距会随当时的负载和启动时间变化。

## 先看没有参与历史采集的种子

设备为 Apple M5、M4（均支持 MPS 和 CPU）与 Ubuntu 22.04.5 的 Intel Core Ultra 7 265 CPU。两台 Mac 的 Python 为 3.13.14、PyTorch 为 2.15.0，Ubuntu 为 3.10.12 和 2.10.0+cpu。协调程序使用仅安装基础 wheel 的常驻 Python 进程，每次提交重新启动训练进程。下表均为秒，保留三位小数。各列使用相同训练程序。

| 每种子步数与起始种子 | 最快手动单机 | M5＋M4 双 MPS | 双 MPS＋Ubuntu CPU | 三台 CPU 各跑一个 | 按历史选择 | 相对最快手动 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 12 步，94821 | Ubuntu CPU 1.071 | 4.554 | 4.626 | — | Ubuntu CPU 1.076 | +0.55% |
| 12 步，94831 | Ubuntu CPU 1.060 | 4.460 | 4.926 | — | Ubuntu CPU 1.080 | +1.89% |
| 各 48 步，94921～94923 | M4 CPU 1.280 | 10.500 | 11.626 | 1.270 | 独立并行 1.342 | +5.63% |
| 各 48 步，94931～94933 | M4 CPU 1.181 | 10.509 | 12.634 | 1.346 | 独立并行 1.225 | +3.71% |

- 先按历史选机，单任务与三个种子的相对差距中位数分别为 1.22% 和 4.67%。每类只有两组留出，各自最差为 1.89% 和 5.63%。每种模式独立实跑，选择同一个方案也会有波动。
- 单任务的三机 `AutoDevices` 冷校准、命中缓存、零试跑回退的中位耗时依次为 20.272、4.009、4.433 秒。两组各实测 11 个候选，现场选机和缓存都选到 Ubuntu CPU，零试跑回退到 M5 MPS。11 个候选包括五个单设备、各 Mac 本机混合、双 MPS、五设备全员和 M5 MPS 分别配 M4 CPU 或 Ubuntu CPU。**双 MPS 加 Ubuntu CPU** 作为手动三机对照，当前自动候选没有这个精确组合。未证明加入该候选有收益。
- 历史来自前两轮固定对照。若特意采集，单任务要花 39.947 秒、三种子要花 77.844 秒。已知合适设备时，直接指定它就不需要这些开销。先做的两轮与两个留出轮各自隔离，后者只读取相同初始记录的副本。

## 每次重新启动调度程序

另用四组新种子交错运行 24 条命令。每条命令从创建调度进程前计时到退出，包含检查既有 SSH 主连接、选择、启动与回收、训练、验证、独立对照和写入历史。**手动列也经过同一命令行入口**。单任务只复测 Ubuntu CPU，三种子只比较 M4 CPU 和三台 CPU 独立并行。下表的差距对每组先求相对该组最快手动耗时的百分比，再取中位数和最大值。

| 任务与策略 | 命令中位秒数 | 相对手动中位差 | 最差 |
| --- | ---: | ---: | ---: |
| 12 步，固定 Ubuntu CPU | 1.390 | — | — |
| 12 步，自动选择 Ubuntu CPU | 1.445 | +3.19% | +5.95% |
| 三个种子，固定 M4 CPU 连续训练 | 1.716 | — | — |
| 三个种子，固定三台 CPU 独立并行 | 1.601 | — | — |
| 三个种子，默认自动选择独立并行 | 1.661 | +3.23% | +16.95% |
| 三个种子，保守模式选择 M4 CPU | 1.594 | −0.27% | +7.41% |

保守模式只在有可用单设备对照时生效。默认选择依据历史中位数，独立并行 1.222 秒，比 M4 CPU 的 1.291 秒快约 5.3%。可选的 `--conservative` 通过 `Payback` 检查两边均有重复测量，并要求多设备的最慢记录仍比单机最快记录快超过 5%。这里 1.252 对 1.274 秒未达门槛，所以选了单机。这些极值只描述已有样本。保守模式在四组中有两组快于默认，两组慢于默认。负差距来自独立运行的计时波动，不作为稳定提速依据。该选项仅供示例选择，不改动框架默认值。

## 测试边界

- 每步 7 个合成样本，微批最多 3 个，FP32、无 dropout、静态分片、SGD 带动量。每进程一个 PyTorch CPU 线程。每个种子重新建立模型和优化器，输入顺序不变。单机连续跑三个种子只启动一次，联合训练也复用一次启动，三台独立并行各启动一次。并行验证的是三个提交时间重叠，未测内核同时执行的比例。
- 使用 `ExperimentHistory` 对完整请求定价。每种独立并行分工在外层算作一个需同时占用多台设备的方案，计划字段 `joint` 表示预约多设备。具体执行以 `chosen` 为准，`parallel` 下三个模型互不交换梯度，`trio` 下三台共享一次更新。不会把整批耗时拆给单个任务。自动选择只比已有合格记录的方案。独跑耗时变化超过 15% 时丢弃旧段。
- 每次正式训练对照独立 CPU 整批的逐步损失、参数、优化器与验证 MAE。实测最大绝对差分别为 3.58e-7、2.38e-7、2.68e-7、1.04e-7。主对照同时记录了各端实际样本序号及每个种子的最终权重摘要。Ubuntu 没有 NumPy，使用普通张量路径。不同主机的 PyTorch 版本与 CPU 不同，不能把差距归因于芯片本身。
- 两轮都不含安装、文件部署、首次 SSH 认证及复制初始历史。主对照包含按需开关隧道，复用已运行的调度进程。命令对照含调度进程启动，但只复测短名单。主机在同一信任域且各自能生成完整输入。测试材料不含私有数据、预训练权重或登录凭证。没有测试 CUDA、大模型、外部用户和真实数据迁移。
- 另做 4 次辅助机缺席与空历史验证。先关闭 Ubuntu 连接，历史决策改选 M4 CPU。再关闭 M4 连接，三个种子都在 M5 CPU 上完成。另用空目录提交两个单任务，第一个回退本地 CPU，第二个复用了第一条新记录。只在提交前检查可用性，任务启动后失败不会自动重提。[中途退出和恢复](CLUSTER_RECOVERY.md)另有独立测试。

## 复核和使用

[主对照回执](fleet-dev50.json)包含 78 次提交、154 次训练。[冷启动及辅助机缺席](fleet-commands-dev50.json)另含 28 次提交、62 次训练。用同份源码的标准库 Python 离线检查，不接触网络，也不会重训。

```sh
python -B -S benchmarks/check_fleet.py
python -B -S -m unittest discover -s tests/python -p test_fleet_report.py
```

**只提交需要的任务**。先按[三机配置](CLUSTER_RECOVERY.md#实机复跑)准备三个环境、主机名一致的本地 `cluster.json` 和两条私有 SSH 主连接。两台辅助机各自将 [fleet_forecast.py](fleet_forecast.py) 和 [forecast.py](../examples/forecast.py) 放在 `~/.forest-p/dev50/fleet/`，解释器沿用 `~/.forest-p/dev50/venv/bin/python`。不要发送历史库或私有 SSH 配置。以下命令从源码根目录、已安装 dev50 的调度环境中运行。指定已有本机训练解释器。如果 PyTorch 版本不同，追加 `--versions`，按本机、第二台 Mac、Ubuntu 顺序提供三项准确版本。

```bash
common=(--config cluster.json --worker-python "$PWD/.venv/bin/python"
  --mac mac-helper "$HOME/.ssh/config" "$HOME/.ssh/forecast-mac.sock"
  --ubuntu ubuntu-helper "$HOME/.ssh/config" "$HOME/.ssh/forecast-ubuntu.sock")
python -IB examples/fleet_request.py "${common[@]}" --history .training/prices --seeds 301 --plan-only
python -IB examples/fleet_request.py "${common[@]}" --history .training/prices --seeds 301 --mode linux
python -IB examples/fleet_request.py "${common[@]}" --history .training/prices --seeds 302 303
```

`--plan-only` 读取可用记录，不执行训练。`--mode` 可以明确指定 `m5cpu`、`m4cpu`、`linux`、`m5mps`、`m4mps`、`pair`、`mixed`、`trio` 或 `parallel`。`mixed` 使用 M5 MPS 与 Ubuntu CPU。对三种子请求增加 `--count 3 --steps 48`，每个起始种子接下去两个整数也会训练。示例不会为补历史而自动试跑所有设备。没有历史时回退 M5 CPU，只有一种方案有记录时不能推断它全局最优。连接消失后保留原参数，程序会检测缺失的套接字并排除相关方案。硬件、网络或训练环境发生变化时，使用新的 `--revision` 或新的历史目录。默认有效期一小时。

**复跑完整对照**。以下命令会实际运行整组任务。前两项使用新目录。最后一项读取两份初始记录的副本。保持调度环境、解释器、连接参数和文件版本一致。脚本每次核对同一版本和训练脚本摘要，遇到失败即停止。

```bash
python -IB benchmarks/measure_fleet.py "${common[@]}" --out .training/one --count 1 --first-seed 94801
python -IB benchmarks/measure_fleet.py "${common[@]}" --out .training/three --count 3 --first-seed 94901
python -IB benchmarks/recheck_fleet.py --single-prior .training/one/prior --sweep-prior .training/three/prior \
  --output .training/cold -- "${common[@]}"
```

主对照按轮次输出每次请求的 JSON。前两轮固定方法顺序相反，第 3、4 轮分别在固定对照前后按相同历史选择。复测时可以把原命令的 `--out` 路径接 `/prior` 作为示例的 `--history`，请先复制一份，保持基准的原始记录不变。
