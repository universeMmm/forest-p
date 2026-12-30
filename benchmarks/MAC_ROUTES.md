# 两台 Mac 上先选主机还是先登记设备

这项对照用[时序预测 Transformer](../examples/forecast.py)训练 12 步。两台主机均有相同的合成数据生成器，可以独立完成全部计算。每步 7 条样本，每次前反向最多 3 条。每次先核对整批 CPU 参考的逐步损失、模型、优化器和验证值，再比较命令用时。多设备运行还核对每步实际分片与最终副本摘要。首台是 M5，第二台是 M4。

## 这两台 Mac 的结果

2026-12-25，forest-p 0.5.0.dev50，Python 3.13.14，PyTorch 2.15.0。对这组短任务，**直接在 M4 CPU 上运行耗时最短**。下表为完整命令的秒数。直接启动没有调度进程，其余各列使用基础调度环境。

| 留出种子 | 直接 M4 CPU | 按历史启动 | 双机零试跑 | 现场试跑 | 复用试跑 | 固定双 GPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 84522 | 1.120 | 1.572 | 4.908 | 18.449 | 4.318 | 4.865 |
| 84523 | 1.047 | 1.590 | 4.380 | 19.231 | 4.833 | 5.061 |

按历史启动时，基础调度环境选择了 M5 CPU。相对各自最快的直接启动，它多用时间的中位数为 46.17%，最差为 51.97%，超过 5% 的初期目标。完整调度环境按历史选了 M4 CPU，用时 2.489、2.515 秒。它的两条 CPU 历史仅相差 0.00068 秒。两种环境分别采集初始五项固定对照花了 11.876、16.060 秒，未计入表中的复用成本。专为一项短任务采集这些记录得不偿失。

控制设备不变时，五种固定方案与两个留出种子形成十对对照。基础调度环境每对均更快，节省 0.746～1.219 秒，中位数 0.977 秒。两种环境都在四次完整试跑及相应的缓存复用中选中了 M4 CPU。单看缓存选择阶段仅约 0.12 秒，整个命令仍要花 4.318～5.491 秒。先建立双机协作再选单机的启动成本仍然很高。

54 次均通过质量核对。与各自整批 CPU 参考相比，最大逐步损失差 2.38×10⁻⁷，最大验证差 5.96×10⁻⁸，最大模型和优化器状态差分别为 5.96×10⁻⁸ 和 1.19×10⁻⁷。两次留出只改变模型初始化，合成输入固定。结果限于当前启动方式、两台 Mac、短训练和已连接的 SSH 会话，无法据此推断其他任务、长训练或 CUDA 的收益。

## 比较方法

- **直接启动**只启动一个训练进程。四个对照分别使用 M5 CPU、M5 GPU、M4 CPU、M4 GPU。每个留出种子用四项中最快的合格结果作基准。远端通过已建立的 SSH 主连接启动。
- **完整调度环境**与训练进程使用相同的 Python 环境。导入 forest-p 时，调度进程也会初始化可选 PyTorch 支持。
- **基础调度环境**只安装基础版 forest-p。用 `--worker-python` 指定训练环境，训练流程不变。完整与基础调度环境均先运行五种固定方案，分别保存自己的计时。两个留出种子使用同一份初始记录的独立副本。
- **启动前按历史选择**通过 `ExperimentHistory` 对比四个单设备和固定双 GPU。只启动所选任务。没有合格历史时，此项测试报告失败。用作历史的首组运行若本来就有必要，可计作已有工作，否则单列取得成本。
- **先登记再选择**使用 `AutoDevices`。零预算路径直接回退，强制试跑路径逐一比较九种组合，每组一次冷更新和三次热更新。复用路径要求命中该种子刚产生的完整缓存，不能用零预算回退冒充命中。多机入口即使只选单设备，也要启动两个协调进程。双 GPU 固定对照直接指定两台 MPS。
- **计时**从外层脚本创建子进程前到退出，包含本次调度、脚本导入、按需建立反向转发、训练、质量检查和进程回收。主机间通过 SSH 回环转发，先等 M5 上的 TCPStore 开始监听再启动 M4。连接准备、安装、首次 SSH 认证、文件同步、历史数据库复制与事后复核不计。调度器的历史预测只覆盖任务执行窗口，不包含调度程序自身启动。首次试跑与后续复用分别计时。

## 复核原始记录

[54 条命令的脱敏记录](mac-routes-dev50.json)包含固定方案、逐候选耗时、两轮留出对照和样本索引。用同版工作区、标准库 Python 执行以下命令。校验程序重算候选评分、历史选择、样本覆盖和耗时差距。离线复核无法证明机器物理隔离，也不会再次训练。

```sh
python -B -S benchmarks/check_mac_routes.py
```

## 用自己的两台 Mac 复测

两端使用同一版通用 wheel，训练环境安装 `[lora]`，包含 NumPy。协调端额外建立一个未安装 PyTorch、只安装同版基础 wheel 的独立环境。双方各自准备 `cluster.json`，使用两台 Mac 的实际主机名，顺序相同。主机名通过 `python -c "import socket; print(socket.gethostname())"` 查询。下例仅使用回环地址，主机间需要已授权的 SSH 反向端口转发。测试不需要预训练权重。

```json
{
  "nodes": ["first-mac.local", "second-mac.local"],
  "prefix": "forecast-pair",
  "master_addr": "127.0.0.1",
  "master_port": 29588,
  "timeout_seconds": 90
}
```

将同版 [mac_forecast.py](mac_forecast.py)、[forecast.py](../examples/forecast.py) 和 `cluster.json` 放在辅助机同一测试目录。在主机上先按自己的 SSH 配置连接，核对主机指纹。下面假定 SSH 配置文件中已定义 `helper`，辅助机目录相对其登录目录，远端 Python 路径相对该测试目录。若使用其它路径，请自行相应调整。

```sh
mkdir -p -m 700 .training/forecast-ssh
ssh -F ~/.ssh/config -M -N -S "$PWD/.training/forecast-ssh/control" helper
```

第二个终端在同一项目根目录运行。以下命令包含真实训练，输出目录须为新目录。先确认两台 Mac 处于合适负载。若整组中的任意命令失败，脚本会停止并保留日志。每次复测请保留失败记录并使用新目录。

```sh
python -B -S benchmarks/measure_mac_routes.py \
  --config cluster.json --host helper --ssh-config ~/.ssh/config \
  --socket "$PWD/.training/forecast-ssh/control" \
  --remote-dir forecast-pair --remote-python ../train/bin/python \
  --base-python .training/base/bin/python --worker-python .training/train/bin/python \
  --output .training/mac-route-test
ssh -F ~/.ssh/config -S "$PWD/.training/forecast-ssh/control" -O exit helper
python -B -S benchmarks/check_mac_routes.py --collect .training/mac-route-test --report .training/routes.json
```

单独试一个方案可用 [run_mac_forecast.py](run_mac_forecast.py)，以同样的连接参数、`--worker-python`、`--history-dir`、`--environment`、`--seed` 和 `--mode` 调用。在设备、链路或软件版本变化时换用新的环境标识和缓存目录。单独指定 `--mode probe` 需要新的校准目录，`--mode reuse` 需要同种子、同历史目录和有效缓存。工具只适用于此固定的两台 Mac、两端各一块 MPS 与 CPU 的对照。
