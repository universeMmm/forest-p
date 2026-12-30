# 保留必需主机，按最后一次提交恢复

dev54 第三轮使用一台 Apple M5 上的独立进程和 FileStore，分别让 CPU、MPS 承担控制进程。辅助主机是另一个本机进程。未模拟物理网络、掉电、磁盘损坏模式或机房时钟差异。

## 使用方式

在所有主机上，从首次启动开始给 [elastic.launch](../python/forest_p/elastic.py) 传相同的 `required_first=True`。默认仍为原控制机在首位，其余按物理编号排序。以下片段只展示调用方负责的设置。每次启动传全新的 `attempt`，会合服务由必需主机持有并保持运行。

```python
from forest_p import elastic
from forest_p.cluster import AutoDevices

def launch_node(worker, store, node, attempt, job):
    policy = AutoDevices(None, steps=job.steps, workload=job.checkpoints.workload,
                         fixed_devices=("cpu",) * 8, root_node=4)
    return elastic.launch(worker, store=store, node_rank=node, prefix=attempt,
                          required=(4, 7), optional=(1,), required_first=True,
                          store_node_rank=7, optional_wait_seconds=3,
                          device_selection=policy)
```

`worker(ctx)` 在各进程重建同一静态 `TrainingJob` 后执行 `job.run(ctx)`。上述物理 ID 为 4、7 和 1。主机 4 是控制机，7 持有协调服务，1 可缺席。设备与根费用按物理 ID 索引，故示例提供 8 个槽位。注册后顺序是 4、7、1，辅助机缺席时为 4、7。所有参与者在同一准入策略上达成一致。每台固定一名进程时，必需主机恰好组成原有进程前缀。使用不同设备集合、非连续挑选进程或自动选组时要另外核对前缀。

确认此前所有训练进程退出，保留原本的控制机、数据和断点目录，更换会合前缀。仅当要显式缩机时设置 `Checkpoints(..., resume=True, allow_shrink=True)`。如果仍有辅助机，只有旧名单最末的一段可以退出。多名辅助机中间缺席时，可对全部主机设置 `optional_wait_seconds=0`，只保留必需组。不能在丢失主机后重新编号并冒充旧主机。已有按默认顺序写入的记录不会被重排。

## 验收协议

[脚本](validate_required_hosts.py) 在临时目录从本轮候选通用 wheel 生成 Qwen2 Q/V LoRA 脚本。PyTorch 2.15.0、Transformers 4.57.6、PEFT 0.18.1。随机小配置，FP32，秩 8，微批上限 2，每步全局 5 行，共 4 步。每步的有效预测数分别为 16、0、35、11，更新 3 次。每个完成的分支都与独立的整批 CPU 循环比较逐步损失、验证损失、模型和动量，绝对容差 0.0002。另核对各步分片、已退出成员的样本、幸存进程的随机状态摘要与断点提交次数。

1. 常规全量同步并保存完整断点，与 `frozen_base=True` 加 `omit_frozen=True` 交叉核对。模型与数据完全相同。另跑一次从启动时即缺少辅助机的两进程任务。
2. 在提交第 3 步后，让由脚本启动的辅助进程在下一次读批时退出，要求所有启动器报错。确认只留下 1、2、3 三代提交。分别复制此目录给独立分支。
3. 原拓扑和保留必需组两条路径均从 3 开始。再破坏临时副本中的第 3 代内容，要求回退至 2、跳过一份摘要不符的文件。重复完成的任务必须从 4 开始，原断点摘要不变，零新增提交，零新增训练传输。

| 控制进程 | 最大绝对差 | 方案 | 梯度上传 / 字节 | 权重下载 / 字节 | 末代断点 / 字节 | 启动到退出 / 秒 |
|---|---:|---|---:|---:|---:|---:|
| [CPU](required-cpu-dev54.json) | 3.34 × 10⁻⁷ | 全量 | 19,879 | 395,348 | 110,546 | 6.674 |
| CPU | 同组 | 冻结基座 | 19,883 | 29,790 | 60,095 | 4.819 |
| [MPS](required-mps-dev54.json) | 4.43 × 10⁻⁷ | 全量 | 19,879 | 395,344 | 110,927 | 5.715 |
| MPS | 同组 | 冻结基座 | 19,879 | 29,774 | 60,476 | 4.831 |

传输量是两个辅助进程在训练阶段实际写入梯度与读取权重的 Store 值长度合计，含值封装，不含初始化、断点、控制消息和网络协议。跳过冻结参数主要减少下行，梯度上行基本不变。各路径只运行一次。时间包含准入、启动、加载、训练、写盘、整批复核和退出，不含目录复制、破坏副本和事后复核。CPU 保留必需组续训耗时 4.443 秒，同拓扑 9.285 秒。MPS 则为 7.416 秒和 5.926 秒。不可据此决定是否缩机或声称性能收益。

## 重现

用同版源码与已安装的 `[lora]` 通用 wheel。临时目录自动清理，只保存不含主机名、路径、模型权重的摘要。首次运行指定新输出。检查以前的收据无需训练或安装 PyTorch，可选 `--wheel` 只接受对应实验包的摘要。

```sh
python -IB benchmarks/validate_required_hosts.py --device cpu --wheel /path/to/forest_p-0.5.0.dev54-py3-none-any.whl --output local.json
python3 -IBS benchmarks/validate_required_hosts.py --check benchmarks/required-cpu-dev54.json
python3 -IBS benchmarks/validate_required_hosts.py --check benchmarks/required-mps-dev54.json
```
