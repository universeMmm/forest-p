# dev54 的 Python 与训练依赖复核

第八轮要解决两个安装问题。只有基础包时，历史数据应能在支持的 Python 版本上复算。安装训练依赖下限时，用户仍应能在同一台机器上完成训练、恢复和独立重载。本轮只改验收工具、测试和文档，沿用[第五轮通用 wheel](DEV54.md#最终通用-wheel-的独立复测)。结果均来自一台 Apple M5、macOS arm64。

## 不安装训练依赖

在团队包的 `source` 目录运行。只有 Git 仓库时可以直接执行第一条命令。后三条需要原始 wheel 和空的 Python 环境。

```sh
python3 -IBS benchmarks/check_dev54.py
WHEEL=../release/forest_p-0.5.0.dev54-py3-none-any.whl
python -m pip install --no-index --no-deps "$WHEEL"
python -IB benchmarks/check_installation.py --wheel "$WHEEL"
```

| 环境 | 安装与模块检查 | 旧记录 | dev54 记录 | 生成并检查脚本语法 |
|---|---|---|---|---|
| CPython 3.10.21 | 118/118 | 40/40 | 15/15 | 5/5 |
| CPython 3.11.16 | 118/118 | 40/40 | 15/15 | 5/5 |
| CPython 3.12.14 | 118/118 | 40/40 | 15/15 | 5/5 |
| CPython 3.13.14 | 118/118 | 40/40 | 15/15 | 5/5 |
| CPython 3.14.7 | 118/118 | 40/40 | 15/15 | 5/5 |

五次均在项目外新建临时环境，使用 uv 离线安装原 wheel、检查依赖，生成线性回归和四个 Transformers 模板，并读取一份从第 2 步恢复的旧报告。模板在各版本生成的文件摘要一致。基础环境没有执行训练。CPython 3.9.6 试装时因版本低于 3.10 被拒绝。

第七轮首次在 3.10 和 3.11 复核时，旧记录只通过 39 份。[试跑窗口](PROBE_WINDOWS.md)的一处准备耗时因浮点加法顺序相差约 `2.22e-16` 秒。[复算器](check_probe_budget.py)现在先按当前环境求和，若整组摘要不符，再尝试精确求和与逐项累加。必须由同一种规则重建所有成员，完整摘要匹配后仍要检查原始计时、候选、评分与实际决策。没有更改历史 JSON 或放宽误差门槛。[回归](../tests/python/test_probe_summation.py)覆盖两个方向、混用算法、变更输入和相邻浮点值。第五轮封存的源码归档保留旧检查程序，复算请使用当前源码。

## 在最低版本的训练环境复测

只对 **标准 CPython 3.10、macOS 14 及以上的 arm64 二进制包** 提供这份[依赖清单](requirements-darwin-arm64-py310-lora.txt)。本轮实测解释器为 3.10.21。PyTorch 2.7.0、Transformers 4.51.0、PEFT 0.17.0 分别取项目声明的训练依赖下限。其他依赖固定为本次解析的版本。此组合用于复现测试，部署请按所在平台另行评估和验证依赖。安装前先核对可信来源和 wheel。

在团队包的 `source` 目录执行。联网准备依赖和离线安装可以在同平台的两台机器完成。请将依赖目录与团队包一起转移，保留原始文件名。在已有目标环境中安装时避免沿用其他项目的依赖。

```sh
python3.10 -m venv .venv310
source .venv310/bin/activate
WHEEL=../release/forest_p-0.5.0.dev54-py3-none-any.whl
PINS=benchmarks/requirements-darwin-arm64-py310-lora.txt
python -IBS benchmarks/check_dev54.py --wheel "$WHEEL"
python -m pip download --dest wheelhouse -r "$PINS"
python -m pip install --no-index --find-links wheelhouse -r "$PINS"
python -m pip install --no-index --no-deps "$WHEEL"
python -m pip check
python -IB benchmarks/check_installation.py --wheel "$WHEEL"
forest-p doctor --device cpu --train
forest-p doctor --device mps --train
```

原包应显示 `supplied_wheel.measured=true`，SHA-256 为 `58f89c295155cb35dde34e40f435b00915b582c2352c4105e37cae9e4a946eb5`。依赖文件只锁定 27 个第三方 wheel。用 pip 23.0.1 在另一空环境离线安装后逐项核对包版本，`pip check` 通过。单独修改一个依赖的期望摘要后，pip 拒绝了安装。清单没有包含任何第三方二进制包。

### 在自己的机器上生成新记录

以下命令会执行训练。先设置上节的 `WHEEL`，并在空输出目录中使用尚不存在的文件名。要测 Apple GPU，将 `device` 改为 `mps`。需要 CUDA 时请独立配置平台环境，当前清单不适用。每个程序可用 `--check 文件名` 单独复算对应输出。

```sh
device=cpu
python -IB benchmarks/validate_cli.py --device "$device" --output "cli-$device.json"
python -IB benchmarks/validate_hf_templates.py --device "$device" --wheel "$WHEEL" --lora --output "templates-$device.json"
python -IB benchmarks/validate_required_hosts.py --device "$device" --wheel "$WHEEL" --output "required-$device.json"
python -B -m unittest discover -s tests/python
```

## 本机测到了什么

[CPU 命令行](minimum-cli-cpu-dev54.json)与 [MPS 命令行](minimum-cli-mps-dev54.json)各执行 8 次命令，均在添加 Transformers 前通过。命令各自的墙钟时间合计分别为 14.435 秒和 13.559 秒，包含启动、检查、示例与恢复。每种仅一遍，运行次序和缓存不同，无法据此比较设备速度。命令行记录保存 Python、PyTorch 和训练包版本，没有 wheel 摘要。后续四份记录均带原通用 wheel 摘要，模板记录另含依赖版本。三进程记录本身不带依赖版本。

按[模型模板协议](HF_TEMPLATES.md#对照协议)训练随机初始化的 BERT、GPT-2、Qwen2 和 Qwen2 Q/V LoRA。每个任务有一次连续 4 步和一次从第 2 步恢复至第 4 步的对照，全掩码步跳过更新，最后一批不满。独立 CPU 整批参考、导出重载门槛为绝对差 0.0002，恢复门槛为 0.000001。

| 训练设备 | 通过模板 | 对整批参考最大差 | 重载最大差 | 恢复最大差 |
|---|---|---|---|---|
| [CPU](minimum-templates-cpu-dev54.json) | 4/4 | 5.791 × 10⁻⁷ 以内 | 0 | 0 |
| [MPS](minimum-templates-mps-dev54.json) | 4/4 | 7.153 × 10⁻⁷ 以内 | 4.769 × 10⁻⁷ 以内 | 5.588 × 10⁻⁹ 以内 |

MPS 的 BERT 模型、优化器和导出摘要未逐位一致，数值通过原门槛。Transformers 对 GPT-2 提示使用默认因果损失，对 Qwen2 提示 eager 注意力没有实现滑动窗口。这里只验证了短输入，未验证长上下文、滑动窗口或此组合下的预训练权重。

按[必需主机协议](REQUIRED_HOSTS.md)使用本机三个进程和 FileStore。分别执行全量、精简、缺少可选进程、执行中退出、原组重试、保留必需组、损坏回退和重复恢复。下表为全量到精简的字节变化，传输量仅计训练时两个辅助进程读写的 Store 值。

| 控制进程 | 权重下行 | 梯度上行 | 断点 | 整批参考最大差 |
|---|---|---|---|---|
| [CPU](minimum-required-cpu-dev54.json) | 395,358 → 29,794 | 19,883 → 19,884 | 110,546 → 60,095 | 3.338 × 10⁻⁷ 以内 |
| [MPS](minimum-required-mps-dev54.json) | 395,340 → 29,768 | 19,883 → 19,880 | 110,927 → 60,476 | 5.518 × 10⁻⁷ 以内 |

冻结基座减少了权重下行和断点大小，梯度上行基本不变。该实验没有实体网络传输，不能推断跨机加速或掉电恢复能力。

## 回归边界

最低版本环境的首次诊断出现 3 项失败和 3 项错误。基础环境测试曾把已安装的第三方库一并重新加入搜索路径，模拟 Qwen 队列时替换了另一个模块的比较函数，两个 MPS 测试还假定旧版本具备设备名查询和专用着色器。修复后隔离被测包，直接绑定被测模块，分别验证原生回退的输出、梯度和具备条件时的专用内核。未修改训练模块、质量判定或默认设备策略。

| 安装组合 | 测试方法数 | 通过 | 含跳过项的方法 | 失败 |
|---|---|---|---|---|
| CPython 3.10.21，PyTorch 2.7.0，通用 | 2,590 | 2,515 | 75 | 0 |
| CPython 3.13.14，PyTorch 2.15.0，通用 | 2,590 | 2,557 | 33 | 0 |
| CPython 3.13.14，PyTorch 2.15.0，原生扩展 | 2,590 | 2,573 | 17 | 0 |

分别统计，三组不能相加。第一组的 `unittest` 显示 91 次跳过，其中有 16 次是同一方法内的额外子用例。共同跳过的 17 项依赖 CUDA 或 Linux 共享内存。通用版另有 16 项原生编解码或压缩依赖测试跳过。最低版本组合还有部分 Metal 专用内核、编译上下文和 DeepSeek V2 测试不具备运行条件。团队包的 `TEAM_VALIDATION.json` 保留分项原因、基础安装矩阵和重新安装后的训练自检结果。
