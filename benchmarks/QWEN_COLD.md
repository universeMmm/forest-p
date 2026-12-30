# 从空历史开始交付 Qwen 适配器

2026-12-25 · forest-p 0.5.0.dev51 · [训练入口](../examples/qwen_deliver.py) · [实测记录](qwen-cold-dev51.json) · [复核工具](check_qwen_cold.py)

**两台机器都准备好时，四批独立任务可以边训练边积累计时。** 在 M5 和 M4 上，从空历史开始，在学习模式下交付八份 Qwen2.5-0.5B 适配器共用 58.509 秒。比用时最短的固定单机节省 49.33%，比逐项联合训练节省 62.90%。学习路径只训练用户指定的八份模型。为检验结果，本次研究另跑 32 次固定安排，调度器无法读取这些对照。

## 选择哪种模式

- 已经确定两机可以各跑一个独立种子时，`--mode split` 直接分工。
- 每次都希望按合格记录作决定时，默认 `auto` 不会自行探索。缺少合格历史时只考虑本机回退。
- 两台机器上都允许训练，并且预计连续提交至少三批相同工作时，可以显式使用 `--mode learn --remaining N`。N 包括本批，每次调用只运行两份任务。控制端第一次按预先允许的方式分工，第二次用本来就要做的下一批确认，第三次开始可能复用。只有这种分工有记录时，调度器无法知道未测单机或联训是否更快。
- 启动时缺少 M4 主连接，自动模式和学习模式只考虑本机。手动 `remote`、`joint`、`split` 需要已认证的连接。若已有合格本机计划，辅助机回来后不会自动覆盖它来重做探索。可以明确选择一次手动分工，后续再看确认条件。

### 四批全部完成时间

单位为秒。每批有两个新种子。M5、M4 列是对应机器依次完成两个任务，联训列是两台机器一起依次训练每个种子。分工列是 M5 跑第一份，同时 M4 跑第二份。差距按 `100 × (学习路径 / 最快固定安排 − 1)` 计算，正值表示更慢。

| 种子 | 学习路径动作 | 学习路径 | 手动分工 | M5 | M4 | 联训 | 差距 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 95401、95402 | 首次分工 | 14.364 | 14.455 | 27.886 | 28.930 | 39.785 | -0.63% |
| 95403、95404 | 确认分工 | 14.491 | 14.501 | 31.672 | 28.616 | 38.469 | -0.07% |
| 95405、95406 | 使用历史 | 14.362 | 14.553 | 27.960 | 28.975 | 38.574 | -1.31% |
| 95407、95408 | 使用历史 | 15.292 | 14.500 | 30.065 | 28.955 | 40.876 | +5.46% |
| 四批累计 | | 58.509 | 58.009 | 117.583 | 115.476 | 157.704 | +0.86% |

每批先与同批最快固定安排比较，差距中位数 -0.35%，最差 +5.46%。累计行与四批合计最快的同一种固定安排比较。学习和手动分工实际使用相同资源。小幅用时差受系统状态和先后顺序影响，不足以说明其中一种调度方式更快。每批仅有两个独立种子，不能据此推断单个模型跨机联训会提速。

**历史如何建立。** 第一批没有并发证据，只有用户显式允许探索、没有合格方案、候选未受限制、至少剩三批时，才会按预先声明的分工执行。一次成功记录仅供确认，至少还要有本批及下一批。若已有合格计划，只有相容区间上界仍比其估计快超过 5% 才允许确认。两次近期、质量合格、实际重叠的稳定执行才能形成可用的分工估计。计时偏离历史中位数超过 15% 后不会自动补跑确认。缺少安全回退时停止，保留手动入口。执行前重新检查历史有效期和计划一致性。

历史默认有效一小时。版本、脚本、路径、SSH 配置、语料和 `--revision` 参与隔离。导出、回传适配器的历史与以前仅计时的实验分开。机器、负载或链路变化时应更换 `--revision`。没有自动监测远端负载。训练中断网不会自动改派。

## 验收边界

- M5 16 GB、M4 24 GB，MPS，每进程四个 CPU 线程。FP32 AdamW，学习率 0.0001，Q/V LoRA 秩 8、alpha 16。每份适配器含 96 个张量、540,672 个可训练参数，权重文件 2,175,168 字节。每份训练 32 步，全局批量 2，微批 1。Tiny Shakespeare 固定训练 64 段、验证 8 段，最长 64 个词元，有效目标数 2,978 和 375。
- 首批依次执行学习、M5、M4、联训、手动分工，每批反转顺序。学习历史从空库开始，每次只追加这一路的真实请求。每个固定对照使用独立目录。上次完整采集八条对照投入 219.49 秒，此次学习路径额外校准任务为零。两次测量的计时边界不同，不能直接相减。
- 批次计时从已启动的控制进程开始处理这次请求到工作进程退出、两份文件校验发布和历史写入完成。包含连接检查、计划、工作进程启动、装载、训练、验证、导出、M4 单机结果回传与联训转发。排除安装、模型分发、建立 SSH 主连接、控制器首次启动和两端预检、最后汇总、独立重载检查。
- 40 次训练均通过逐步有效目标数、样本分片、冻结基座、同种子初值和验证损失检查。相同种子下，逐步训练损失最大差 2.40×10⁻⁶，最终验证损失最大差 6.51×10⁻⁷。另在 MPS 上重载全部 40 份适配器，逐份比对参数和验证损失，最大差 0，容差 0.0002。首次用 PEFT 加载，后续完整替换适配器张量，核对冻结基座未变。导出和重载仅证明此任务的权重可用，未评估通用生成质量。

## 在本机复核

在补充包根目录运行。离线复算历史和比较结果需要 Python 3.13、SQLite 与包内的通用 wheel，不需要模型或 SSH。源码目录也可使用已安装同版本 wheel 的解释器。

```sh
python -m venv .controller
. .controller/bin/activate
python -m pip install --no-index --no-deps dist/0.5.0.dev51/forest_p-0.5.0.dev51-py3-none-any.whl
python -IB benchmarks/check_qwen_cold.py --check-sources
```

[复核器](check_qwen_cold.py)会在临时目录重新创建空的历史库。每批先按当时的剩余预算复算计划，再按实际任务的起止时刻和质量反馈写入学习路径。四种固定对照只用于比较。复核器检查实际重叠、主机代号、任务顺序、逐步损失、文件摘要和重载结果。原始主机摘要经核对后替换为固定代号。记录可以检查内部一致性，无法凭 JSON 独立证明物理主机身份、真实时间或文件来源。

### 试用随包的两份适配器

补充包 `forest-p-0.5.0.dev51-qwen-delivery.zip` 中的 `samples/seed-95401` 和 `samples/seed-95402` 来自第一批的 M5 和 M4。两份均为短程验收样本，未评估生成质量。未包含基座、分词器和语料。使用你信任的原始基座和适配器。示例显式传入基座，忽略配置中训练环境的相对路径。

1. 令 `MODEL` 指向本机 [Qwen2.5-0.5B 的固定版本](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987)，保留许可证与分词器。未量化的 `model.safetensors` 为 988,097,824 字节，SHA-256 为 `88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342`。
2. 令 `WORKER_PYTHON` 指向本机安装了同一 wheel 和 LoRA 依赖的 Python。实测为 Python 3.13.14、PyTorch 2.15.0、Transformers 4.57.6、PEFT 0.18.1、safetensors 0.8.0。需要新建训练环境时可按以下命令安装。安装依赖可能需要联网。

```sh
python -m venv .worker
WORKER_PYTHON="$PWD/.worker/bin/python"
"$WORKER_PYTHON" -m pip install 'dist/0.5.0.dev51/forest_p-0.5.0.dev51-py3-none-any.whl[lora]' \
  torch==2.15.0 transformers==4.57.6 peft==0.18.1 safetensors==0.8.0
```

3. 用 [本地推理示例](../examples/use_qwen_delivery.py)加载一份交付结果。脚本会核对文件、基座和适配器参数，冻结整个模型，然后做贪心生成。输入应为 `seed-N` 目录，里面同时有 `report.json` 和 `adapter/`。使用训练结果时把目录换成自己的交付路径。

```sh
"$WORKER_PYTHON" -IB examples/use_qwen_delivery.py --model-dir "$MODEL" \
  --delivery samples/seed-95402 --device cpu --prompt 'The river ran' --max-new-tokens 12
```

4. 若还需要核对验证损失，使用下面的固定语料。第一条命令仅在缺少原文时下载 Tiny Shakespeare 并核对摘要。第二条命令要求新的目录。[重载复核脚本](check_qwen_deliveries.py)只读取本机文件，不训练。验证整个训练输出时把 `--root` 换成对应目录，修改预期数量并指定新报告路径。

```sh
python -BS benchmarks/train.py prepare --data .training/tiny-shakespeare.txt
python -BS benchmarks/run_qwen_trials.py --prepare-only --corpus .training/tiny-shakespeare.txt --output .training/qwen-fixture
"$WORKER_PYTHON" -IB benchmarks/check_qwen_deliveries.py --model-dir "$MODEL" \
  --fixture .training/qwen-fixture --root samples --expect-count 2 --device cpu \
  --output .training/reload-samples.json
```

## 两台 Mac 从空历史开始

M5 使用上面的控制环境和本地训练环境。M4 预先安装同一通用 wheel 和相同依赖。工作进程路径为 `~/.forest-p/dev51/venv/bin/python`，基座和分词器放在 `~/.forest-p/dev51/qwen/model`。在 M4 的 `~/.forest-p/dev51/qwen/t1/` 下准备以下文件。

- `fixture/train.txt`、`fixture/validation.txt`，使用刚生成的两份文本。
- `examples/finetune_qwen.py`。
- `benchmarks/__init__.py`、`benchmarks/qwen_cluster.py`、`benchmarks/_payload_meter.py`、`benchmarks/qwen_phases.py`、`benchmarks/qwen_weights.py`。

M5 上设置 `SSH_CONFIG`、`SSH_SOCKET`、`PEER`，分别为可信 SSH 配置、已认证主连接套接字和配置中的 M4 别名。两机使用不同主机名。联训需要允许回环反向转发，默认端口为 29597。控制器不会分发模型或训练脚本。远程单机产生的文件在 M4 的 `t1/job…/` 下保留一份，包含相对基座路径的 PEFT 配置不宜直接当作可自动下载的模型标识。

```sh
deliver_qwen_pair() {
  python -IB examples/qwen_deliver.py --model-dir "$MODEL" --fixture .training/qwen-fixture \
    --worker-python "$WORKER_PYTHON" --ssh-config "$SSH_CONFIG" --socket "$SSH_SOCKET" \
    --host "$PEER" "$@"
}

# 仅查看本批选择，不分发任务或加载模型。
deliver_qwen_pair --mode learn --remaining 4 --history .training/delivery-history --plan-only

# 每次只交付指定的两个种子，下一次按预计剩余批次重新规划。
deliver_qwen_pair --mode learn --remaining 4 --first-seed 96201 --history .training/delivery-history --output .training/batch-1
deliver_qwen_pair --mode learn --remaining 3 --first-seed 96203 --history .training/delivery-history --output .training/batch-2
deliver_qwen_pair --mode auto --first-seed 96205 --history .training/delivery-history --output .training/batch-3
deliver_qwen_pair --mode auto --first-seed 96207 --history .training/delivery-history --output .training/batch-4
```

每批生成两个目录，例如 `.training/batch-1/seed-96201/adapter/`。适配器是供推理使用的权重，不能单独恢复优化器、随机状态或数据游标。目录按种子分别发布。若同批另一项失败，已交付的项不会被删除。检查 `request.json`、日志和已生成的回执，再决定重试范围。再次执行必须指定新的输出目录。

### 重跑全部实测

`study` 单独建立历史并训练全部对照，合计 40 次。日常提交不需要运行。工作区保留私有原件，复核时再输出脱敏归档。

```sh
deliver_qwen_pair --mode study --output .training/cold-study
"$WORKER_PYTHON" -IB benchmarks/check_qwen_deliveries.py --model-dir "$MODEL" \
  --fixture .training/qwen-fixture --root .training/cold-study --expect-count 40 \
  --device mps --output .training/reload-study.json
python -IB benchmarks/check_qwen_cold.py --collect .training/cold-study \
  --reload .training/reload-study.json --output .training/cold-results.json --check-sources
```
