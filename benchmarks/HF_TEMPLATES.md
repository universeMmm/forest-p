# 在已安装环境接入变长词元数据

dev54 第二轮在空目录生成了四份可修改的训练脚本。入口、恢复和导出命令见 [README](../README.md#接入-transformers)。所有模型使用 Transformers 随机初始化的小配置、关闭 dropout，未下载权重。真实的微调另见 [Qwen2.5-0.5B](QWEN_VALIDATION.md)。

## 让自己的脚本按索引提供批次

```python
from forest_p.hf import TokenBatches, causal_lm_loss
from forest_p.training import TrainingJob

def make_lm_job(model_factory, optimizer_factory, rows, lengths, order):
    batches = TokenBatches(rows, lengths, batch_size=5, task="causal_lm",
                           pad_token_id=0, order=order, pad_to_multiple_of=4)
    return TrainingJob(model_factory, optimizer_factory, batches, causal_lm_loss,
                       steps=batches.steps, batch_size=5, normalization="tokens",
                       microbatch_size=2, dynamic=False)
```

- `rows` 实现 `len` 和整数下标读取，每行返回字典。先选好列，避免把额外字段误传给模型。输入 `input_ids` 是非负整数序列，长度与 `lengths[index]` 一致。可给出同长度的二值 `attention_mask`。请使用符合基座词表和最大上下文长度的 ID 和填充宽度。
- `task="classification"` 需要标量整数 `labels`，可含 `token_type_ids`，搭配 `classification_loss`。因果语言模型可直接用 `input_ids` 作为目标，也可提供同长度、未经平移的 `labels`。两者均用 `-100` 忽略标签。因果损失只计前后位置都有效的预测对。
- 可传入固定的 `order` 指定乱序、子集或重复轮次。只保留长度、顺序和每步宽度。构造时不读取词元，训练时只读对应切片。每一步使用整批最大宽度对齐到给定倍数，跨分片相同。末步不足一批时，空位只显示一个填充词元，所有目标均忽略。物理行数包括这些占位，目标数不包括。使用带跨样本状态的模型时应另外验证占位的影响。
- 固定长度、顺序与填充策略进入选择历史与断点契约。即使两种顺序的宽度表相同，也禁止互换恢复。前缀训练仍传完整的计划。不要在 `__getitem__` 中做不可回放的随机处理。词元值不参与 `plan_sha256`，变更数据、分词器、外部代码或基座时应更新 `workload_revision`，保留原脚本和数据用于原有断点。

## 对照协议

[验收程序](validate_hf_templates.py)先核对 wheel 与安装目录，再逐个生成脚本。每次执行命令均启动独立 Python 进程，强制离线。对每个模型连续跑 4 步，另一次先跑 2 步，查看断点剩余量后恢复到第 4 步。原生 CPU 对照直接使用模型自带损失、真实行数与整批计算，不调用训练引擎的目标计数和补齐逻辑。比较每步损失、有效目标、更新次数、验证损失、模型和优化器，浮点绝对容差 0.0002。导出后独立重建 CPU 模型、校验摘要、重载并重新验证。

两条路径必须保留配置、随机状态、非持久缓冲、调度器、分片、有效目标和整数计数。浮点训练损失、导出、参数、动量及验证的重启最大绝对差要求不超过 0.000001，同时保留内容摘要。第二步全掩码、第四步不足整批，4 步共 3 次更新。BERT 有 13 个分类目标，其他任务各有 62 个预测目标。Qwen2 LoRA 使用精简断点和秩 8 的 Q/V 适配器，共 4 个张量、896 个可训练参数。

## 本机结果

2026-12-29 在同一台 Apple M5、PyTorch 2.15.0、Transformers 4.57.6 和 PEFT 0.18.1 上，从同一份 dev54 第二轮候选 wheel 分别运行 [CPU](hf-templates-cpu-dev54.json) 和 [MPS](hf-templates-mps-dev54.json)。两组有并发，收据中的命令用时仅供排查，不用于比较速度。此处的 wheel 摘要只对应本轮构建。

| 设备 | 模板通过 | 对整批 CPU 参考最大差 | 分段与连续最大差 | 在 CPU 重载的验证损失与原值最大差 |
|---|---:|---:|---:|---:|
| CPU | 4/4 | 5.79 × 10⁻⁷ | 0 | 0 |
| MPS | 4/4 | 7.15 × 10⁻⁷ | 3.73 × 10⁻⁹ | 4.77 × 10⁻⁷ |

开发时逐字节比较在 MPS 的 BERT 动量缓冲上失败。额外三次相同种子、不中断的运行也有浮点差异，最大动量差为 5.59 × 10⁻⁹。改为同时检查绝对差与记录内容摘要后重跑。表中仅 MPS 的 BERT 优化器摘要不同，无逐位可复现保证。本轮未使用 CUDA 或真实用户数据。

## 从自己的短文本开始

源码包中的 [byte_lm.py](../examples/byte_lm.py) 为每行建立文件偏移、长度和摘要。每次只读所需行并检查内容，训练与验证文件的完整摘要都进入工作负载版本。它将每个 UTF-8 字节作为一个词元，另加行首和行尾，最长每行 254 字节。超长行明确报错，不静默截断。词表和权重与预训练 GPT-2 不通用。

```sh
forest-p train examples/byte_lm.py --device cpu --require-check --checkpoint-dir text-run --steps 1
forest-p resume examples/byte_lm.py --require-check --checkpoint-dir text-run --export-weights text.pt
```

默认使用源码包的两个文本文件。可设置 `FOREST_P_TEXT_TRAIN` 和 `FOREST_P_TEXT_VALID` 指向自己的训练与验证文件，均为每行一个 UTF-8 文档。小规模复核会再跑一遍完整 CPU 参考，耗时应计入使用成本。示例用于验收接入，未验证模型在实际任务上的泛化能力。

## 独立复核

用标准库检查收据的完整性、脚本来源与各门槛。提供匹配的实验 wheel 时可加 `--wheel` 核对摘要。重算摘要只能检查内容一致性，不能独立证明原始运行发生过。

```sh
python3 -IBS benchmarks/validate_hf_templates.py --check benchmarks/hf-templates-cpu-dev54.json
python3 -IBS benchmarks/validate_hf_templates.py --check benchmarks/hf-templates-mps-dev54.json
```

从解压的源码包运行新的对照。使用已安装该 wheel 和 `[lora]` 依赖的 Python，输出指定新文件。只有 `[hf]` 时省略 `--lora`，会检查前三种模型。

```sh
python -IB benchmarks/validate_hf_templates.py --wheel /path/to/forest_p-0.5.0.dev54-py3-none-any.whl \
  --device cpu --lora --output cpu-local.json
```
