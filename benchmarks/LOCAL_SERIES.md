# 在同一进程验证多个独立种子

[项目首页](../README.md#在同一进程跑多个种子) · [本机选择](../DEVICE_SELECTION.md#多种子训练怎样使用历史) · [运行示例](../examples/local_series.py) · [计时与复核](compare_local_series.py)

本机训练入口适合一台机器上的一组同类任务。每个任务只用一台设备，后续任务可以选不同设备。需要多设备联合训练时用 `cluster.launch`。需要同时安排多项实验时见[实验分工](../EXPERIMENT_GUIDE.md)。

## 接入和验收

`job.local(key)` 创建计划。`preview_seeds(seeds)` 返回当前每个种子的预览，不启动 worker、写入历史或预演尚未发生的负载变化。`run_seeds(seeds, check=check)` 在同一进程按顺序执行，每个种子独立创建临时 FileStore、模型、优化器、可选调度器和随机状态。没有常驻后台进程。传入非空列表或元组，种子为无符号 64 位整数，低 32 位须互异，避免低位相同的随机流被当成独立样本。训练种子不会替你改变批次回调中的固定数据顺序。

每次完成后，`check(job, result)` 取得实际使用的作业和 `TrainingResult`，可读取模型、优化器、训练记录和验证值，返回带有 `quality_ok=True` 的 JSON 字典。切勿返回权重、张量或非有限数。需要保存产物时应按任务和种子分别保存，并允许完成后重复验收。回调在正式用时写入前运行，最终设备决策和历史写入状态见返回行中的 `selection`，回调内还没有完整记录。库单独保护核对回调中的默认随机状态。共享迭代器、外部数据源、全局缓存和回调自行保留的对象由使用者负责。

| 返回字段 | 含义 |
| --- | --- |
| `seed`、`devices`、`selection` | 实际种子、设备列表、最终选择报告 |
| `steps`、`optimizer_steps`、`valid_tokens` | 总批次数、实际优化器更新次数、有效目标总数。按样本归一化时最后一项为 `None` |
| `resumed_from_step` | 读取的断点步数，新训练为 0 |
| `run_seconds`、`check_seconds` | 单次入口用时及其中的核对用时，后者已包含在前者内 |
| `metrics` | 核对回调返回的 JSON 数据副本 |

核对失败时立即抛出异常，后续种子不启动，已经保存的断点不会删除。校准数据在正式训练前生成。质量检查约束本次正式训练成功计时，不能撤销先前的探测或应用的外部写入。复用期间请勿并发修改环境变量、线程数、默认随机状态或模型工厂。需要隔离这些副作用时逐个启动进程。

## 中断后继续训练

在源码根目录使用安装后的通用 wheel。以下命令有意先只跑前两个种子，模拟第三个尚未开始。把 `forecast` 换成 `masked_gpt` 即可测试 GPT-2，请为另一模型使用新目录。

```sh
python -m pip install "../forest_p-0.5.0.dev50-py3-none-any.whl[hf]"
python examples/local_series.py forecast --seeds 17 18 --device cpu --steps 2 --checkpoint-dir ./series-1
python examples/local_series.py forecast --seeds 17 18 19 --steps 4 --checkpoint-dir ./series-1 --resume --start-missing --preview-only
python examples/local_series.py forecast --seeds 17 18 19 --steps 4 --checkpoint-dir ./series-1 --resume --start-missing
python examples/local_series.py forecast --seeds 17 18 19 --steps 4 --checkpoint-dir ./series-1 --resume
```

- 断点命名使用原始断点任务名与当前种子。改顺序、缩减列表或延长总步数不会改名。与 `plan.run()` 的单次断点分开保存。使用原先的数据、工厂、优化器和调度配置，在本地使用支持原子硬链接的文件系统。每个断点目录只能有一个写入者。
- 第一次恢复时，前两项由原有 CPU 断点继续，第三项按当前自动策略从头启动，可能选择加速器。已有任务不能通过 `device` 改设备。最后一条命令再次验证所有结果，不新增训练步。快照在验证前提交，检查结果不能只看步数。
- `--start-missing` 只允许第一项有正式快照、缺失任务连续位于末尾的情形。缺失包括没有目录、空目录或只有未提交的暂存文件。误删整个尾部目录也会触发重新训练。若必须保持手动指定的设备，可只恢复已保存的种子，再对新种子单独指定设备。
- 无法读取、格式异常或只有损坏的正式快照时停止。若有更早且完整的同任务快照，按原恢复协议回退。只有较早的完整快照时，可能需要重做最近几步。

## 计时对照

在一台有可用 MPS 和 CPU 的 Mac 上，使用安装到独立环境中的 `forest-p[hf]`。需要系统临时目录位于源码树之外，启动前不设置 `PYTHONPYCACHEPREFIX`。输出使用尚未存在的新文件。

```sh
python -B benchmarks/compare_local_series.py --output series-new.json
python -B -S benchmarks/compare_local_series.py --check series-new.json
```

1. 用同一 Python 解释器调用包内的 `forest_p_prepare`，为 PyTorch 和优化器创建临时私有字节码目录。准备一次，记录实际总秒数、文件数和字节数。后续所有方案均从同一目录读取，子进程使用 `-s -B`，没有用户包和新增字节码写入。Transformers 的额外导入时间仍计入各进程。首轮下载、安装依赖和系统文件缓存冷启动未作对照。
2. 将三份示例脚本原样复制到源码树外。每个模型在 CPU、M5 分别运行两批手动对照，每批三个种子，第二批交换设备顺序。使用 46001 至 46006。只给历史方案复制这些观察记录，单列采集成本。每组首项有两次、后续项有四次同位置类别的手动观察，后者中的相邻样本共用进程。
3. 每个模型另取 46111 至 46113 和 46121 至 46123 两批。第一批按固定的八个方案顺序执行，第二批逆序。每种设备策略分别测分开启动三个进程和共用一个进程。所有任务均用单线程 CPU 设置并运行四步，固定合成数据。每个种子都重新初始化并按整批参考检查。观察任务不参与测试组的速度排名。
4. 四种设备策略为固定 CPU、固定 M5、默认和使用手动历史。后者使用 `local_fallback="interval"` 且新试跑预算为 0。常规历史规则充分时可以直接推荐设备，回退区间只在需要回退时使用。不同策略和不同批次使用独立的起始历史副本，同一批次允许后续种子读取先前已写入的记录。对照不替换系统计时，也不注入延迟。

每个进程记录解释器启动、依赖导入、调用入口和从父进程启动到退出的总时间。总时间包含导入、选择、训练、验证、独立参考、报告编码与退出。统一准备、复制脚本及隔离历史副本在计时外。逐次启动的成本是三个进程的实测时间之和。复用节省比例为 `100 × (1 − 共用进程耗时 / 逐次启动耗时)`，越大越好。自动选择与更快的同组固定设备都使用共用进程，差距为 `100 × (自动耗时 / 更快固定耗时 − 1)`，正数表示更慢。用户若专门为选择额外采集历史，还需把相应的手动观察成本计入。

## 从交付包复核

在 dev50 交付包解出的源码目录，使用 Python 标准库从上一级目录的 `VALIDATION.json` 读取结果。保留同版源码文件。

```sh
python -B -S - <<'PY'
import json
from pathlib import Path
data = json.loads(Path("../VALIDATION.json").read_bytes())["examples"]
for field, name in (("local_series", "series.json"), ("cycle_resume_dev46", "cycle.json")):
    with open(name, "x", encoding="utf-8") as out:
        json.dump(data[field], out, allow_nan=False)
PY
python -B -S benchmarks/compare_local_series.py --check series.json
python -B -S benchmarks/check_cycle_resume.py --check cycle.json
```

`local-series-v1` 复核示例摘要、启动方式、进程与任务数量、设备来源、正式计时、首项与后续项的历史隔离、参考差异、种子顺序、逐批耗时和汇总。数值参考采用 `check_training` 默认容差，报告另外要求各最大绝对差不超过 1e-5，同一种子所有 CPU 指标相同。复核不重新运行模型或证明物理机器身份。变长恢复沿用独立的 CPU 复核入口。上轮的单次接入与恢复流程见[本机入口对照](LOCAL_ENTRY.md)。
