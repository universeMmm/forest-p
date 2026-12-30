# 单设备训练的启动成本与权重更新

[项目首页](../README.md#小模型先测-cpu) · [选择设备](../DEVICE_SELECTION.md#单设备是否需要独立进程) · [梯度环境](TRAINING_CONTEXT.md)

**已知 CPU 适合当前模型时，先用普通单机入口。** 需要选择设备、记录历史或检查回退原因时，再比较集群入口。若只选一块设备，可以显式允许它在启动器内运行。这样能省去一次 Python 导入，但不能保证训练循环也会更快。

## 为什么要重新核对权重

在旧版中，若外层 `torch.autocast` 的作用域跨越多个优化步骤，下一步前向可能用到更新前缓存的低精度权重。复现使用 CPU BF16、单输入无偏置线性层，权重从 0 开始，输入和目标均为 1。SGD 学习率为 0.25，均方误差的梯度为 `2 * (w - 1)`，每步应减半到目标的距离。

| 直接或同进程执行 | 三步训练损失 | 最终权重 | 验证损失 |
| --- | --- | ---: | ---: |
| 修复前，外层 CPU 自动混合精度 | 1、1、1 | 1.5 | 1 |
| dev37 候选版本 | 1、0.25、0.0625 | 0.875 | 0.015625 |

`HybridTrainer.step` 在进入及退出时清空 PyTorch 的自动混合精度权重缓存，异常退出也清理。该操作可能使进程中其他代码重新转换权重。调用者的精度、缓存开关和梯度模式保持原设置。新进程不会继承调用者的自动混合精度上下文，验证脚本在前向显式启用 CPU BF16，直接、同进程及子进程三条路径都核对每一步。范围限于此 CPU 例子，尚未验证 CUDA 混合精度、动态损失缩放或所有优化器的组合。

## 候选版本的同机对照

下表是 dev37 预构建时的实测。dev38 的新对照见[首次试跑和正式训练历史](LOCAL_TRIALS.md)。随后为非主进程增加了报告读取保护。这些对照只运行单个正式工作进程。dev37 最终安装包用相同协议重新采集，见交付包顶层 `README.md` 和 `VALIDATION.json` 的 `examples`。请分开看这两次测量。

一台 Apple M5 Mac，CPU 四线程。各任务从新 Python 进程启动到退出，含选择、训练、验证、写结果与清理。时间单位为秒。每组内按相同输入和初值运行，第二组逆序。按每组固定 CPU 和固定 MPS 中的较短总时间作参照，计算 `100 × (本路径用时 / 参照用时 − 1)`。指定设备走集群入口，固定设备走原生单机入口。最差值是两组差距中的较大值。差距未含历史采集，若为此次任务专门收集历史，请看含采集总耗时。

### 原生 Transformer

`torch.nn.Transformer` 复制任务，SGD，每步 7 个样本。两个种子 55751、55752 改变初始模型，使用同一批输入和验证集。每条路径 512 步。开启复用前，分别为子进程和同进程各收集两次 96 步校准，种子 55741、55742。每次请求都从对应模式的原始历史开始。共同制备导入文件用时 3.717 秒，复制历史与制备导入文件在表外。

| 方式 | 正序设备 | 逆序设备 | 两轮总耗时 | 其中训练循环 | 其中工作进程导入 | 含采集总耗时 | 耗时差距中位数 / 最差 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 固定 CPU | CPU | CPU | 7.345 | 4.693 | 0.000 | 7.345 | +0.00% / +0.00% |
| 固定 MPS | MPS | MPS | 18.016 | 15.601 | 0.000 | 18.016 | +147.77% / +157.09% |
| 指定 CPU，子进程 | CPU（手动） | CPU（手动） | 7.543 | 3.492 | 1.590 | 7.543 | +9.92% / +37.23% |
| 指定 CPU，同进程 | CPU（手动） | CPU（手动） | 5.689 | 3.576 | 0.000 | 5.689 | -17.86% / -0.17% |
| 零预算，子进程 | MPS（回退） | MPS（回退） | 20.775 | 16.062 | 2.033 | 20.775 | +188.11% / +207.98% |
| 零预算，同进程 | MPS（回退） | MPS（回退） | 29.563 | 26.148 | 0.000 | 29.563 | +329.55% / +431.83% |
| 请求复用，子进程 | CPU（复用） | CPU（复用） | 11.159 | 5.547 | 2.432 | 23.032 | +56.91% / +75.73% |
| 请求复用，单设备同进程 | CPU（复用） | CPU（复用） | 7.394 | 4.856 | 0.000 | 17.090 | +3.73% / +15.27% |

同组验证损失最大差约 1.19 × 10⁻⁷。已有历史时，两种执行方式都选到了 CPU。只为两次任务采集历史，同进程复用共用 17.09 秒，直接指定普通单机 CPU 共用 7.35 秒。没有历史时，零预算都回退到 MPS。此时同进程虽减少导入，训练循环合计却多用了约 10 秒。即使同样选择 CPU，同一设备各次执行的时间也会变动。

### TinyDecoder

Tiny Shakespeare，四层，宽度 256，四头，前馈宽度 1024，FP32 AdamW。全局批量 16，序列长 128，CPU 微批 8，MPS 微批 16。每条路径 64 步。种子 55761、55762 分别制备权重和输入，共用验证集。两次数据制备共用 2.381 秒，单独计费。该脚本没有预先制备导入文件。

| 方式 | 正序设备 | 逆序设备 | 两轮总耗时 | 其中训练循环 | 其中工作进程导入 | 含采集总耗时 | 耗时差距中位数 / 最差 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 固定 CPU | CPU | CPU | 8.758 | 6.468 | 0.000 | 8.758 | +55.51% / +71.43% |
| 固定 MPS | MPS | MPS | 5.696 | 3.113 | 0.000 | 5.696 | +0.00% / +0.00% |
| 零预算，同进程 | MPS（回退） | MPS（回退） | 5.971 | 3.028 | 0.000 | 5.971 | +4.52% / +7.34% |
| 零预算，子进程 | MPS（回退） | MPS（回退） | 8.497 | 2.970 | 2.283 | 8.497 | +49.16% / +49.32% |

同组验证损失最大差约 2.38 × 10⁻⁷。两个种子下零预算都选中 MPS。每种模型仅两组，不能据此保证同进程的收益、5% 目标或其他机器的设备排序。两种模型的输入、优化器与导入准备方式不同，绝对用时不能横向比较。

## 复现

从解压的同版源码目录执行，使用新文件名。安装通用 wheel 及 `torch,load` 依赖。CPU 权重检查可单独运行。两组性能对照还需要 MPS 和 CPU。TinyDecoder 需要[准备语料](../README.md#准备-tinydecoder-语料)，本次使用的文件 SHA-256 为 `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`。

```sh
unset PYTHONPYCACHEPREFIX
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python -B benchmarks/validate_autocast.py --device cpu --output autocast.json
python -B benchmarks/compare_single_launch.py --output single-launch.json
python -B benchmarks/compare_decoder_launch.py --data .training/tiny-shakespeare.txt --output decoder-launch.json
```

也可以直接复核交付包的记录。下面的脚本假设 `VALIDATION.json` 位于当前源码目录的上一级。若已自行采集同名文件，直接运行末尾三条检查命令。

```sh
python -B -S - <<'PY'
import json
from pathlib import Path
data = json.loads(Path("../VALIDATION.json").read_bytes())
for name in ("single_launch", "decoder_launch", "autocast"):
    with Path(name.replace("_", "-") + ".json").open("x", encoding="utf-8") as stream:
        json.dump(data["examples"][name], stream, allow_nan=False)
PY
python -B -S benchmarks/validate_autocast.py --check autocast.json
python -B -S benchmarks/compare_single_launch.py --check single-launch.json
python -B -S benchmarks/compare_decoder_launch.py --check decoder-launch.json
```

若要复核上面两张候选表，将提取范围改为 `("single_launch", "decoder_launch")`，把 `data["examples"]` 改为 `data["candidate_studies"]`，并只运行两个比较脚本。离线检查可验证记录中的路径、质量、阶段耗时和汇总关系，无法据此重建设备温度或后台负载。

## 如何看时间

Transformer 报告的 `phases_s` 把端到端用时分为解释器启动、脚本导入、准备、选择、派发、工作进程导入、训练循环、回调内其余工作、返回和退出。派发从准备启动到进入训练函数，扣除选择和额外的工作进程导入。返回段包含回传结果，退出还包含输出和清理。比较这些分段时请勿再叠加 `selection_explanation.execution`。后者由库从正式执行开始计时，已将工作进程导入计入派发，且回调边界更宽。
