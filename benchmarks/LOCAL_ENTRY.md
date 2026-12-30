# 用现有训练脚本选择设备和恢复

[返回接入示例](../README.md#从自己的脚本选择一台设备) · [设备选择与断点](../DEVICE_SELECTION.md#在自己的脚本中选择本地设备) · [离线复核脚本](compare_local_entry.py)

## 两个用例

[时序预测](../examples/forecast.py)用原生 PyTorch TransformerEncoder 预测两个未来采样点，每步的 7 个样本按 3、3、1 切分。[带掩码的 GPT-2](../examples/masked_gpt.py) 使用随机初始化的单层模型，每步 5 条序列按 2、2、1 切分，四步分别有 32、31、30、29 个有效目标。两个脚本均提供 `make_job()` 与独立整批训练对照 `compare(result, job)`，不需要预训练权重。

两份模型脚本沿用 dev44 补充包版本。新入口只需添加 [local_entry.py](../examples/local_entry.py)。其中 `run_part` 用 4 行代码配置本机任务、预览和取回最终结果。[旧入口对照](_local_entry_client.py) 中的 `legacy_part` 使用相同策略手动管理设备策略、回调和临时 Store，共 17 行。行数包含函数签名和嵌套回调，排除空行与单独的注释。比较只涵盖两个函数，不含模型、导入、参考实现、CLI 或异常检查。旧入口为本版按相同配置编写的对照，两个入口均开启正式计时解释。修改量不代表真实用户的接入时间。

## 运行

在解压的源码根目录中使用独立虚拟环境安装同版通用 wheel。时序预测只需 `torch`，完整对照另需 `hf`。运行下列简短命令时，`snapshots` 应是尚未使用过的新目录。

```sh
python -m pip install "../forest_p-0.5.0.dev50-py3-none-any.whl[hf]"
python examples/forecast.py
python examples/masked_gpt.py
python examples/local_entry.py masked_gpt --preview-only
python examples/local_entry.py masked_gpt --device cpu --steps 2 --checkpoint-dir ./snapshots
python examples/local_entry.py masked_gpt --resume --steps 4 --checkpoint-dir ./snapshots
```

完整的计时方案限定为单台 Mac 上的 MPS 和 CPU。使用安装版并确保临时目录位于项目外。输出路径需为新文件。脚本启动独立 Python 进程，将两个模型、入口和对照脚本复制到临时目录，清除 `PYTHONPATH`、屏蔽用户包、离线加载 Transformers，使用单线程 CPU。`forest_p` 必须来自当前 Python 安装前缀。用例内种子相同，共用相同的合成数据顺序。种子 45111 按表中顺序执行，45112 完全逆序。

```sh
python -B benchmarks/compare_local_entry.py --output fresh-entry.json
python -B -S benchmarks/compare_local_entry.py --check fresh-entry.json
```

| 记录键 | 实际执行的操作 |
| --- | --- |
| `direct` | 直接连续训练四步，固定 CPU |
| `legacy_resume` | 手写启动器。固定 CPU 训练两步，重新启动任务，自动读取断点续到第四步 |
| `local_resume` | `job.local`。设备、进度和保存间隔与手写启动器相同 |
| `cpu`、`mps` | 本机入口固定一个设备，预览并连续训练四步 |
| `default` | 默认步数预算不够试跑，直接用回退设备 |
| `probe` | `max_probe_fraction=None` 强制比较两台设备，使用新模型正式训练四步 |

每个用例有七次进程启动。两组恢复对照各在同一 Python 进程中调用两次启动器，分别创建 Store 和模型，第二次启动由断点路由。该项比较不涵盖系统崩溃。上面的命令行示例可跨进程恢复。

## 验收与计时

- 每个作业都与一份独立整批 PyTorch 结果核对。`check_training` 使用绝对容差 1e-6、相对容差 1e-5，另要求模型、优化器、损失和验证量的最大绝对差均不超过 1e-5。逐步有效目标数须完全一致。相同种子下所有 CPU 结果的模型、优化器摘要、逐步损失、验证量和对照误差需与连续 CPU 训练一致。
- `wall_seconds` 从父进程启动子进程前量到退出，包括导入、预览、试跑、正式训练、验证、独立参考、状态摘要和退出。单列的 `setup_seconds` 包含启动、导入和作业定义，`run_seconds` 包含入口调用及验证，`reference_seconds` 是独立参考。进程退出和摘要等剩余开销未拆分。依赖安装、统一准备脚本和生成汇总报告不计入。实际用户可以单独记录[安装和改动成本](INTEGRATION_GUIDE.md)。
- 新旧恢复对照直接比较整个进程的总耗时。默认和强制试跑分别与同组 `cpu`、`mps` 中更快的一次比较，差距为 `100 × (方案耗时 / 对照耗时 − 1)`。正数表示耗时更长。每个模型只有两个种子，启动开销和运行顺序都会影响结果。报告不据此更改默认规则。

## 离线复核

在 dev50 交付包解出的源码目录中使用 Python 标准库读取上一层的 `VALIDATION.json`。保留同版脚本，避免源码摘要不匹配。

```sh
python -B -S - <<'PY'
import json
from pathlib import Path
data = json.loads(Path("../VALIDATION.json").read_bytes())["examples"]
for field, name in (("local_entry", "entry.json"), ("cycle_resume_dev45", "cycle.json")):
    with open(name, "x", encoding="utf-8") as out:
        json.dump(data[field], out, allow_nan=False)
PY
python -B -S benchmarks/compare_local_entry.py --check entry.json
python -B -S benchmarks/check_cycle_resume.py --check cycle.json
```

`local-entry-v1` 校验脚本摘要、顺序、设备、恢复位置、探测次数、计时与质量字段并重新计算汇总。它不会从摘要重建权重，也不证明机器身份。另一个检查独立复核 CPU 上两份变长训练从第 3 步恢复到第 7 步。dev44 的历史实验见[手动历史与回退](MANUAL_HISTORY.md)。
