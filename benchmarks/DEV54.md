# 0.5.0.dev54 交付与复核

该开发版供本地安装与评估。通用 wheel 使用普通 PyTorch 接口，原生扩展包额外提供两项可选编解码器。未发布到公共软件包仓库。

## 先确定你拿到的文件

| 内容 | 运行目录 | 无需安装依赖的第一步 |
|---|---|---|
| GitHub 源码 | 含 `pyproject.toml` 的根目录 | `python3 -IBS benchmarks/check_dev54.py` |
| 团队包 | 含 `source` 和 `release` 的根目录 | `python3 -IBS check_team.py` |
| 第五轮完整版或快速入门包 | 含 `START_HERE.md` 的目录 | `python3 -IBS check_bundle.py` |

[源码检查](check_dev54.py)核对 118 个 Python 模块、15 份记录和一份训练依赖清单。第一轮仅有版本与脚本摘要，第二到四轮各使用当时的候选 wheel，第六到八轮使用第五轮封存的通用 wheel。第八轮的两份基础命令行记录未存包摘要。附加 `--wheel` 可比对手边的安装包，`supplied_wheel.measured` 标明文件是否与实测通用包逐字节一致。检查结果中 `trained=false` 表示只复核记录。请使用可信、保留原始换行符的文件。摘要能检测内容变化，不能证明发布者身份。

[第八轮安装与依赖复核](DEV54_COMPAT.md)在 macOS arm64 的 CPython 3.10.21、3.11.16、3.12.14、3.13.14 和 3.14.7 上复核了 15 份记录和 `check_installation.py` 对应的 40 份历史记录。第七轮在 3.10 和 3.11 发现的一处试跑窗口求和差异已修复。请用当前源码核对，原始归档仍保留当时的检查程序。

第五轮之后加入了[按批续跑和计时复用](PAIR_QUEUE.md)与[相同前缀下的变长计划对照](FINITE_SWITCH.md)。第六至八轮的新增内容限于示例、验证工具、测试、实测记录、依赖清单和说明。最新累计测试数见 [README](../README.md#验证与性能对照)。以下回归计数和安装回执只对应第五轮。后文命令按第五轮完整包中解开源码归档后的布局编写。在团队包的 `source` 下使用时，原始 wheel、回执和 `measure_qwen.py` 均在 `../release/`，请将对应的 `../` 前缀换成 `../release/`。

从后续源码重新构建时，新增的示例、测试和记录会进入源码包。项目 README 也会写入 wheel 的包说明。按原发行清单在同一工具链复核，两种 wheel 与第五轮的文件内容差异仅限 `METADATA` 和 `RECORD`。从完整 Git 仓库重建还可能额外打包 `LICENSE`。要按 SHA-256 复核已归档的实验，请使用交付包内原始 wheel。自行重建时应为新测量另外保留回执。

## 分轮候选包的变化与边界

| 场景 | 推荐入口 | 在本机验证到哪里 |
|---|---|---|
| 计划中后段才出现重批次 | [有限步长与手动历史](FINITE_PLAN.md) | 已有手动记录时，六组留出任务的耗时差距中位数 +0.32%。另做专门采集未回本 |
| 直接用脚本接入 BERT、GPT-2、Qwen2、LoRA | [安装后生成模板](HF_TEMPLATES.md) | CPU、MPS 小配置四步训练、分段恢复、整批对照、导出、CPU 重载。MPS 浮点结果不保证逐位一致 |
| 可选辅助机的编号小于必需机器 | [按必需组恢复](REQUIRED_HOSTS.md) | 同机三个进程，固定分片，辅助进程退出和损坏副本回退。多机热插拔未实现 |
| 比较两个种子的总交付时间 | [实验命令](EXPERIMENT_CLI.md) | 六组留出均选 CPU 串行，调度路径相对最快固定对照用时差距中位数 +0.36%。固定对照包括两条串行路径、独立并发和联合训练 |
| 真实 Qwen 基座 | [本地微调](../README.md#用命令行微调并导出-qwen-适配器)、[原控制机恢复](RESUME_ROOT.md) | 基座由用户另备，示例只复核小语料的训练一致性和重载。历史双 Mac 证据使用对应历史版本 |

源码包中各轮 JSON 属于当时的候选构建。每个实验的现场条件、输入、成本口径、逐次用时和已知限制见对应记录。最终包使用另附的回执复核，勿用最终 wheel 摘要替换历史记录中的摘要。计时受系统负载影响，重跑不要求秒数相同。

## 构建与安装

CPython 3.13.14、Apple Silicon。两种构建各执行 2,542 项 Python 回归。通用版 2,509 项通过、33 项跳过，含 16 项原生编解码器或压缩依赖测试。原生扩展版 2,525 项通过、17 项跳过。共同的 17 项需要 CUDA 或 Linux POSIX 共享内存。两版均无失败。首次回归发现旧的恢复路由断言和缺少游标时的解释问题，修正后重建并全量复测。安装验收脚本也已纳入断点提交次数。

```sh
python -IBS benchmarks/check_wheel.py ../forest_p-0.5.0.dev54-py3-none-any.whl
python -m pip install "../forest_p-0.5.0.dev54-py3-none-any.whl[lora,load]"
python -B benchmarks/check_installation.py --wheel ../forest_p-0.5.0.dev54-py3-none-any.whl
python -m unittest discover -s tests/python
cargo test --locked
cargo test --locked --manifest-path cluster/Cargo.toml
```

从源码重建可使用 `python -m pip wheel --no-deps . -w wheels`。当前交付记录包含固定时间戳、隔离源码拷贝、同一工具链的逐字节比对以及测试模块与实际 wheel 的核对。不同环境重建不保证二进制摘要一致。安装覆盖基础、torch、ddp、hf、lora、load、torch 加 load、原生扩展、源码安装九种情况。平台验收只认可实际命令成功和同一份 wheel 的回执。

## 最终通用 wheel 的独立复测

以下实测绑定同一份通用 wheel，SHA-256 为 `58f89c295155cb35dde34e40f435b00915b582c2352c4105e37cae9e4a946eb5`。首次装包验证和历史对照不重复计入新训练数。完整版 `RESULTS.md` 和 `receipts` 提供分组明细，`measure_qwen.py` 可重复五组同质量预训练对照。完整包和快速入门包都附 `START_HERE.md` 和两份 `requirements-darwin-arm64-py313-*.txt`。依赖文件限定本机匹配的 Apple Silicon CPython 3.13 二进制包，PyTorch 和模型需要另备。

| 任务 | 本轮结果 | 如何理解 |
|---|---|---|
| 从安装到第一次训练 | 新 venv 加本机缓存，首次 CPU 自检 7.59 秒，连同分段恢复、导出和报告共 12.66 秒 | 一次自动演练，未计下载和人工接入。另用 pip 在临时空目录复跑全部示例 |
| 非周期序列 | 新环境的手动区间规则 +2.06% / +2.48%，完成一次 CPU 自检后为 +1.30% / +16.71% | 每遍 46 次。同一批种子，分别计算六组留出相对最快合格固定对照的时间差中位数与最差值。另行采集后两遍都未回本 |
| 四个 Transformers 模板 | 最大整批差 7.16×10⁻⁷ 以内，MPS BERT 恢复差 7.46×10⁻⁹ 以内 | 模型、动量或导出可有浮点末位差，CPU 和 MPS 都做了重载 |
| 预训练 Qwen2.5-0.5B | CPU、MPS 各自连续 4 步与 2 步后恢复导出的适配器摘要一致，跨设备摘要不同。三份旧快照副本从 16 到 32 步的验证差不超过 6.52×10⁻⁷ | 使用本地基座，未重新连接物理辅助机 |
| 三进程小 Qwen2 LoRA | CPU 控制时训练阶段权重下发从 395,354 降到 29,792 字节，MPS 控制时从 395,348 降到 29,780 字节 | 同机 Store 计量。已测辅助进程退出、缺席、缩机与回退。上行基本不变 |
| 时序预测双种子命令 | 六组均选择 CPU 串行，时间差 +1.04% / +9.14%，相对整批参考及跨路径最大差 3.13e-07 | 76 份导出重载，38 次提交。额外采集耗时 17.511 秒 |
| 预训练 Qwen 五组双种子 | 同质量对照通过，五批合计用时最短的固定分工为 CPU 串行，学习方案总用时差为 +2.52%。逐组对比最快固定分工为 +6.11% / +13.08%，未达 5% 中位数目标。CPU 独立重载后逐种子极差最大 3.38e-05 | 25 次提交、50 份适配器。安装、基座摘要预检在计时外，独立重载计入每组。8 条训练文本和 2 条验证文本仅用于一致性 |

Python 两种构建的回归与九组安装均通过。Rust 核心 55 项、集群 45 项通过。首次复测非周期任务时，torch 与 forest-p 安装目录没有字节码缓存且运行命令禁止写入。随后执行一次常规 CPU 训练自检，单列费用 3.300 秒，再运行相同脚本。两遍同序，不能从前后差异单独估算缓存收益。短作业的启动费用应纳入对照。

## 复核随包记录

```sh
python -IBS benchmarks/check_platform_receipts.py --wheel ../forest_p-0.5.0.dev54-py3-none-any.whl --hf bert --require darwin/cpu --require darwin/mps ../receipts/darwin-cpu.json ../receipts/darwin-mps.json
python -IBS benchmarks/validate_cli.py --check ../receipts/cli-cpu.json
python -IBS benchmarks/validate_export.py --check ../receipts/export-mps.json
python -IBS benchmarks/validate_resume_root.py --check ../receipts/resume-root.json
python -IBS benchmarks/validate_hf_templates.py --check ../receipts/templates-cpu.json
python -IBS benchmarks/validate_required_hosts.py --check ../receipts/required-mps.json
python -IBS benchmarks/validate_experiment_cli.py --check ../receipts/paired.json --wheel ../forest_p-0.5.0.dev54-py3-none-any.whl
python -IBS benchmarks/validate_finite_plan.py --check ../receipts/finite.json
python -IBS benchmarks/validate_finite_plan.py --check ../receipts/finite-warm.json
python -IBS ../measure_qwen.py --check ../receipts/cold-qwen.json
```

脚本核对的是记录的内部一致性，无法替代目标设备上的独立运行。检查器会拒绝错误的包、缺失的工作和失效的质量条件。若只有源码包，无需最终收据即可使用各轮文档的离线命令。

## 迁移

- 旧的手动设备和 `TrainingJob.run` 调用可继续使用。不设置 `step_classes` 时保持原有周期或固定批次行为。不要在旧任务中途新增计划或修改数据列。
- 继续旧的检查点前请保留原脚本和只读备份。只在原训练已经停止后，用独立副本和新的会合前缀执行。客户端会拒绝错误的拓扑、分片、令牌计数或缓冲状态。恢复间隔可改，语义与基座不可换。
- 跨设备调度只适用于完整模型能装入每个参与设备、受信任且使用相容运行环境的场景。Windows 和 Linux CUDA、物理多机的本版再验、长期故障和独立使用者验证仍待完成。没有针对任意量化、QLoRA、Hugging Face Trainer 的兼容承诺。
