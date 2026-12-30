# 两台 Mac 与一台 Ubuntu 的联训和恢复

2026-12-25 · dev50 通用 wheel。三台实体机各启动一个训练进程。两轮采用同一个种子，以检查能否复现相同的更新。第一轮逐项执行，第二轮用[统一启动脚本](run_cluster_recovery.py)在新目录重跑。两轮结果见[脱敏回执](cluster-recovery-dev50.json)。

| 顺序 | 计算设备 | Python | PyTorch | 职责 |
| --- | --- | --- | --- | --- |
| 0 | Apple M5 MPS | 3.13.14 | 2.15.0 | 协调、优化器、断点、验证和整批参考 |
| 1 | Apple M4 MPS | 3.13.14 | 2.15.0 | 训练 |
| 2 | Ubuntu 22.04.5，Intel Core Ultra 7 265 CPU | 3.10.12 | 2.10.0+cpu | 训练、模拟辅助进程退出 |

固定运行[时序预测 Transformer](../examples/forecast.py)，种子 4417，FP32，dropout 为零，带动量的 SGD。每步 7 个合成样本，每个微批最多 3 个，按样本数加权。使用 `dynamic=False`，每两步保存一次。每端重新生成输入。每次完成时，根节点用常规 PyTorch 在 CPU 上独立初始化、整批训练，逐项比较训练损失、模型、优化器和验证 MAE。原始作业在比较时采用 `check_training` 默认容差。

## 实测结果

| 阶段 | 两轮共同观察 | 第一轮（秒） | 第二轮（秒） |
| --- | --- | ---: | ---: |
| 三机连续训练 | 4 次更新，三端分别处理 10、9、9 个样本，最终权重摘要一致 | 4.774 | 4.825 |
| Ubuntu 子进程退出 | 三端都报告节点 2 退出，只留下第 2 步快照 | 4.219 | 4.117 |
| 三机重启 | 从第 3 步继续，最终权重摘要与连续训练相同 | 4.541 | 4.384 |
| 仅两台 Mac，默认恢复 | 两端在请求首个训练样本前拒绝拓扑变更，快照未变 | 4.088 | 3.662 |
| 仅两台 Mac，允许缩机 | 两台各累计 12 个样本，已退出的 CPU 保留 4 个，合计 28 个 | 4.306 | 4.291 |
| 两台 Mac 完成后重启 | 游标为 4，未再请求训练样本，快照摘要不变，再次验证通过 | 4.167 | 4.202 |

时间从本地启动器拉起到各端启动器退出，包含进程启动、会合、训练或预期失败、成功路径的验证和独立参考。SSH 认证、建隧道、部署与复制断点在计时外。不同阶段的工作量不同，无法由此判断哪种组合更快。

两条恢复路径各自使用同一故障快照的独立副本。前两步分配为 `[3,2,2]`、`[2,3,2]`。三机续训的后两步为 `[2,2,3]`、`[3,2,2]`，缩机后改为 `[4,3]`、`[3,4]`。缩机后的权重摘要与三机连续训练不同，验证 MAE 均为 0.3283403814。所有完成阶段相对独立参考的最大绝对差如下。

| 步损失 | 权重 | 优化器状态 | 验证 MAE |
| ---: | ---: | ---: | ---: |
| 5.11e-8 | 2.98e-8 | 1.49e-7 | 5.96e-8 |

本次只让[测试脚本](cluster_recovery.py)新建的 Ubuntu 训练子进程在第三步读取数据前退出。SSH、主机与协调进程仍可用。每次恢复都重新启动作业，缩机显式设置 `resume=True, allow_shrink=True`，只移除末尾节点。网络中断、整机断电、根节点故障、CUDA、自动选机和预训练模型跨机恢复仍需要单独验证。Ubuntu 使用旧训练环境提供的 PyTorch CPU 依赖，未安装 NumPy，运行有对应提示。单独执行 `python -m forest_p doctor --device cpu --train` 也通过了连续训练和恢复对照。

## 离线复核

从源码根目录运行。只需 Python 标准库。核验器检查每阶段各端的样本索引、累计值、权重摘要、快照沿用关系和独立对照的回执，对四项已记录误差另设 `2e-5` 上限。不会重新加载私有断点或训练。

```sh
python -B -S benchmarks/check_cluster_recovery.py
python -B -S -m unittest discover -s tests/python -p test_cluster_recovery.py
```

## 实机复跑

1. 在三台受信任主机安装同一版 dev50 通用 wheel 和匹配本机的 PyTorch。根节点使用 macOS，需有 `/usr/sbin/lsof`。两台远端的解释器均放在 `~/.forest-p/dev50/venv/bin/python`。将本工作区的 `benchmarks/cluster_recovery.py` 和 `examples/forecast.py` 放在每台远端的 `~/.forest-p/dev50/recovery/` 下。启动器每次核对两个文件的摘要。
2. 在根节点准备私有 SSH 配置与临时主连接。下面的 `mac-helper` 和 `ubuntu-helper` 是 SSH 别名。先确认主机指纹。分别在两个终端执行以下命令，保持连接，测试结束后各按 Ctrl+C。套接字目录仅用户本人可访问。

   ```sh
   ssh -F "$HOME/.ssh/config" -M -N -S "$HOME/.ssh/forecast-mac.sock" mac-helper
   ssh -F "$HOME/.ssh/config" -M -N -S "$HOME/.ssh/forecast-ubuntu.sock" ubuntu-helper
   ```

3. 在本地准备 `cluster.json`。将三个示例名依次改成各机 `socket.gethostname()` 的实际值。选择三端都空闲的高端口。通信走两个临时回环转发，根端监听就绪后才启动远端。每阶段自动生成独立作业前缀。

   ```json
   {"nodes":["local-mac","second-mac","ubuntu"],"master_addr":"127.0.0.1","master_port":29589,"prefix":"forecast","timeout_seconds":65}
   ```

4. 从根节点源码目录执行。`--out` 必须为全新目录。故障注入需要显式启用，只在测试子进程内执行。工作目录包含主机标识与断点，请保留在本地。

   ```sh
   python -IB benchmarks/run_cluster_recovery.py --config cluster.json \
     --mac mac-helper "$HOME/.ssh/config" "$HOME/.ssh/forecast-mac.sock" \
     --ubuntu ubuntu-helper "$HOME/.ssh/config" "$HOME/.ssh/forecast-ubuntu.sock" \
     --out .training/three-host-run --simulate-helper-exit
   python -B -S benchmarks/check_cluster_recovery.py --report .training/three-host-run/report.json
   ```
