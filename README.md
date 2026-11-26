# forest-p

forest-p 是一个面向模型训练的 Python 库。首次导入时，框架自动识别硬件和可用的训练后端，为当前进程选定计算设备。它为 PyTorch 模型提供残差归一化、GELU 前馈层和因果自注意力三个可单独接入的算子。模型继续使用原有权重、自动求导和优化器。专用内核在满足条件的 GPU 上执行，其余输入在原设备上使用 PyTorch 实现。

## 安装与自动设备选择

基础包只需要 Python 3.10+，可以在没有 PyTorch、CUDA 或独立显卡的机器上使用。在源码根目录执行以下两条命令即可安装基础包并查看本机环境。

```sh
python -m pip install .
python -m forest_p
```

第二条命令输出启动时的设备报告。在 Python 中，`import forest_p` 即完成探测，训练可以直接开始。`forest_p.device` 是选定的设备，`forest_p.environment` 提供该进程启动报告的副本。读取报告或开始下一步计算都会复用已有结果。

| 字段 | 回答的问题 |
| --- | --- |
| `hardware` | 操作系统识别到了什么 CPU 和 GPU？ |
| `cuda_driver` | NVIDIA 驱动能否枚举当前进程可见的 GPU？ |
| `cuda_toolkit.nvcc` | 本机能否找到编译 CUDA 扩展所用的 `nvcc`？ |
| `pytorch` | PyTorch 是否已安装、能否加载、可用哪个训练设备？ |

这四项分别探测。例如，Windows 可以识别一张 NVIDIA 显卡，而 CPU 版 PyTorch 会选择 CPU。即使机器上没有 `nvcc`，只要驱动和 CUDA 版 PyTorch 能使用该卡，模型仍可在 GPU 上训练。缺少兼容的 PyTorch 时，基础包照常启动，`forest_p.device` 为字符串 `"cpu"`，报告中的 `pytorch.selected_device` 为 `null`，表示张量训练接口不可用。

## 架构与设备支持

Python 训练适配层使用 PyTorch 2.7+。可以复用已有安装，也可以从源码通过 `python -m pip install ".[torch]"` 安装可选依赖。框架按 CUDA、MPS、CPU 的顺序选择可用设备。自带训练入口省略 `--device` 时会将模型和批次放到所选设备。在自己的模型中，可用 `with forest_p.device:` 在该设备上创建新张量和参数。已有张量按其所在设备执行，调用方也可以显式选择 CPU 或指定 GPU。

| 训练设备 | 算子执行方式 | 验证范围 |
| --- | --- | --- |
| CPU | 三个算子均使用原生 PyTorch | macOS 已验证训练、梯度和双进程数据并行 |
| Apple GPU（macOS） | 通过 MPS 运行。支持的输入使用 Metal 残差归一化内核，M5 另有前馈层与注意力内核 | M5 已验证单卡训练、编译、反向传播和检查点恢复 |
| NVIDIA GPU（Linux、Windows） | CUDA 版 PyTorch 执行模型。加载匹配的 forest-p 扩展后，支持的残差归一化使用 CUDA 内核，前馈层与注意力沿用 PyTorch | 已实现两种系统的扩展构建和派发，真机性能及多卡训练待验证 |

Metal 内核在首次使用时通过 MPS 编译并缓存。NVIDIA 扩展按目标机的 PyTorch、CUDA 和 GPU 架构构建，内核在输入张量所属设备的当前 CUDA 流上执行。三个训练算子都接受 `enabled=False`，便于在相同输入和权重上切换回原生实现。

**可选 CUDA 扩展。** 在已安装 CUDA 版 PyTorch、匹配的 CUDA Toolkit 和 C++ 编译器的环境中，执行 `python -m pip install "setuptools>=68" wheel`。然后在源码根目录运行下列对应命令。Windows 使用配置好 MSVC x64 的开发者 PowerShell。

```sh
# Linux
FOREST_P_BUILD_CUDA=1 python -m pip install --no-build-isolation --no-deps .
```

```powershell
# Windows
$env:FOREST_P_BUILD_CUDA = "1"
python -m pip install --no-build-isolation --no-deps .
Remove-Item Env:FOREST_P_BUILD_CUDA
```

## 训练算子

### 残差归一化

`residual_rms_norm(x, residual, weight)` 先计算 `x + residual`，再沿最后一维执行 RMSNorm，同时返回归一化输出和残差和。Metal 和 CUDA 内核支持连续的 FP32 或 BF16 激活，末维宽度为 1–1024，缩放权重可使用激活精度或 FP32。反向传播会合并两个输出对输入梯度的贡献。下面是一次完整的前向与反向调用。

```python
import forest_p
import torch

with forest_p.device:
    x = torch.randn(2, 128, 256, requires_grad=True)
    weight = torch.nn.Parameter(torch.ones(256))
residual = torch.randn_like(x)

normalized, summed = forest_p.residual_rms_norm(x, residual, weight, eps=1e-5)
loss = normalized.square().mean() + summed.square().mean()
loss.backward()
```

模型已有 `torch.nn.RMSNorm` 时，可以从 `forest_p.nn` 导入 `ResidualRMSNorm`，通过 `ResidualRMSNorm.from_rms_norm(norm)` 复用权重。优化器仍引用同一个参数。

### Apple M5 前馈层

`gelu_mlp(x, up_weight, down_weight)` 计算两个无偏置线性投影及中间的精确 GELU。M5 的 FP32 训练内核在升维投影时保存激活和导数，反向时将隐藏层梯度的矩阵乘法与 GELU 导数相乘合并。专用路径接受连续张量，输入的前置维度展平后至少有 128 行。对于 256 → 1024 → 256 和 512 → 2048 → 512 两种配置，行数分别须为 32 和 64 的倍数。其他宽度、自动混合精度和无梯度推理使用 PyTorch 的线性层和 GELU。

### Apple M5 因果注意力

`packed_causal_attention(qkv)` 接收形状为 `[B, S, 3, H, D]` 的张量，其中第三维依次是查询、键和值。输出形状为 `[B, S, H, D]`。M5 内核支持连续 FP32 输入，批量 `B` 为 1–4，序列长度 `S=512`，头数 `H=8`，头维度 `D=64`。内核跳过因果掩码上三角的矩阵乘法，反向时直接写回 Q、K、V 的梯度。其他有效配置使用 PyTorch 的缩放点积注意力，同样采用因果掩码和零 dropout。

## 分布式训练与作业执行

**PyTorch 数据并行。** `forest_p.distributed.distributed_session` 管理进程组。每个 GPU 进程按本地 rank 绑定设备，`session.wrap(model)` 将模型封装为 `DistributedDataParallel`。CUDA 优先采用 NCCL，也可在具备所需通信能力的环境使用 Gloo。分布式训练示例按 rank 切分全局批量，按有效 token 数归并验证损失，并保存模型、优化器、采样器和各进程的随机状态。可选的 DeepSpeed ZeRO-2 对照使用 CUDA、NCCL 和分片检查点。

**Rust 作业执行器。** 仓库另有一套独立的矩阵与向量执行器。它通过 Tokio 异步提交作业，返回可等待的句柄，按任务依赖和可用资源将工作分块派发给 Rayon CPU 线程池或 Metal 后端。集群组件通过 gRPC 在节点间预留资源、分派作业，并通过检查点恢复已完成的分块。Python 模型训练直接使用 PyTorch 的计算图和进程组。

## 用例与性能

训练用例包含 Tiny Shakespeare 字符级因果语言模型，以及同一四分类任务上的线性分类器和残差 MLP。语言模型基准在同一设备上固定模型、初始参数、训练数据和精度，配对比较开启与关闭 forest-p 的完整训练步。稳态吞吐衡量单位时间内处理的有效 token 数。达到指定验证损失的耗时从进程启动开始，包含编译、训练和验证。

安装训练适配层后，在源码根目录运行 `python benchmarks/classification.py` 即可在自动选定的设备上训练两个分类模型。语言模型也可使用默认设备：

```sh
python benchmarks/train.py prepare --data .training/tiny-shakespeare.txt
python benchmarks/train.py compare --quick --engines eager --pairs 1 --data .training/tiny-shakespeare.txt --output .training/tiny-compare
```

以下为 forest-p 0.4.0 在单张 Apple M5 GPU 上的测量。模型为 8 层 Transformer，含 25,503,232 个参数，序列长度 512，批量 4。两组均使用 PyTorch 2.15.0、FP32、`torch.compile(fullgraph=True)` 和融合 AdamW。

| 指标 | 原生 PyTorch | 开启 forest-p | 配对结果（95% 区间） |
| --- | ---: | ---: | --- |
| 稳态吞吐（有效 token/s） | 14,297 | 17,099 | 提高 18.91%（18.05%–19.78%） |
| 完成 400 步 | 95.22 秒 | 88.46 秒 | 节省 7.00%（6.37%–7.59%） |
| 首次达到验证损失 ≤ 2.40 nats/字符 | 150.13 秒 | 139.98 秒 | 节省 6.53%（5.79%–7.14%） |

绝对值为六个随机种子的中位数，相对变化按同一种子配对计算，区间由配对重采样得到。六对训练均在各自相同的步数达到目标。NVIDIA 基准提供与 Liger Kernel、Transformer Engine 的单卡对照，以及 DDP 与 DeepSpeed ZeRO-2 的多卡对照入口，这些配置的实机成绩尚待测量。

准备好语料后，以下命令在 M5 上复现指定设备和精度的对照。输出目录须为新目录，结果包含吞吐、验证损失曲线和达标时间。

```sh
python benchmarks/train.py compare --workload medium --device mps --precision fp32 --engines compile --pairs 6 --data .training/tiny-shakespeare.txt --output .training/m5-medium
```
