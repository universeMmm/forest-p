# forest-p

forest-p 是一个面向模型训练的 Python 库。首次导入时，框架自动识别硬件和可用的训练后端，为当前进程选定计算设备。它为 PyTorch 模型提供独立 RMSNorm、残差归一化、GELU 前馈层和因果自注意力。模型继续使用原有权重、自动求导和优化器。有多种实现可用时，框架默认根据此前训练步的实测耗时为后续更新选择实现。其余输入在原设备上使用 PyTorch 实现。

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
| CPU | 训练算子使用原生 PyTorch | macOS 已验证训练、梯度和双进程数据并行。Ubuntu 22.04 x86-64 已验证 CPU 训练，以及与 Mac 的 M5 GPU 和 CPU 共同完成严格同步训练 |
| Apple GPU（macOS） | 通过 MPS 运行。支持的输入使用 Metal 残差归一化内核，M5 另有前馈、QKV 投影反向和注意力内核 | M5 已验证单卡训练、编译、反向传播和检查点恢复 |
| NVIDIA GPU（Linux、Windows） | CUDA 版 PyTorch 执行模型。加载匹配的 forest-p 扩展后，支持的残差归一化使用 CUDA 内核，前馈层与注意力沿用 PyTorch | Windows 11 + RTX 4080 已验证 FP32／BF16 单卡训练与检查点恢复。Linux CUDA、多卡与厂商对照待实测 |

Metal 内核在首次使用时通过 MPS 编译并缓存。NVIDIA 扩展按目标机的 PyTorch、CUDA 和 GPU 架构构建，内核在输入张量所属设备的当前 CUDA 流上执行。以下训练算子都接受 `enabled=False`，便于在相同输入和权重上切换回原生实现。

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

### 独立 RMSNorm

`forest_p.rms_norm(x, weight, eps=1e-5)` 沿最后一维做带权 RMSNorm，可直接传入原有的归一化权重。M5 训练内核处理连续、按 16 字节对齐的 FP32 输入和权重，宽度为 256，展平后的行数为 256 至 2,048 之间的 256 整倍数。输入和权重均需要梯度、关闭自动混合精度且 epsilon 为正的正规 FP32 值时，编排器可选择 Metal。其他情况走 PyTorch。支持二阶梯度和全图编译。

### 词嵌入

`forest_p.nn.TokenEmbedding` 可以复用已有词嵌入层。转换保留原权重对象、优化器引用和 `state_dict` 键。

```python
from forest_p.nn import TokenEmbedding

model.tokens = TokenEmbedding.from_embedding(model.tokens)
```

Apple M5 上，FP32 权重形状为 `[65, 512]`、int64 索引形状为 `[4, 512]` 且使用普通稠密梯度时，层保持原生 PyTorch 前向，反向用 Metal 位掩码按输入顺序归约重复 token。CPU、CUDA、其他形状、推理以及设置 padding、`max_norm`、频率缩放或稀疏梯度的配置继续使用 PyTorch。

在三份实际 TinyDecoder 批次上，计入创建位掩码和梯度归约后，嵌入反向的组件吞吐比 MPS 原生原子累加高 **22.68%**。相同输入重复执行的位掩码结果逐位一致。该吞吐对比针对嵌入反向组件。

### Apple M5 前馈层

`gelu_mlp(x, up_weight, down_weight)` 计算两个无偏置线性投影及中间的精确 GELU。M5 的 FP32 训练内核在升维投影时保存激活和导数，反向时将隐藏层梯度的矩阵乘法与 GELU 导数相乘合并。专用路径接受连续张量，输入的前置维度展平后至少有 128 行。对于 256 → 1024 → 256 和 512 → 2048 → 512 两种配置，行数分别须为 32 和 64 的倍数。宽度为 256、行数是 256 至 2,048 之间的 256 整倍数，且三组梯度均有需求时，反向用一次 Metal 派发计算输入梯度和两组权重梯度。对于宽度 256、512 至 2,048 行的 256 整倍数，降维投影可直接读取存储为 `[width, hidden]` 的权重，按 32 × 64 分块执行矩阵乘。该内核不可用时调用 PyTorch 线性层。其他宽度、自动混合精度和无梯度推理使用 PyTorch 的线性层和 GELU。

在进程首次导入 `forest_p` 前设置 `FOREST_P_MPS_FFN_SCALED_FP16=1`，可启用 Apple M5 的局部混合精度前馈。该路径面向连续 FP32 输入 `[4, 512, 512]`、前馈隐藏宽度 2048、三份梯度都需要计算的训练。矩阵乘操作数与保存的 GELU 激活使用 FP16，GELU、导数和矩阵乘累积使用 FP32，权重、输出及返回梯度也保持 FP32。编排器按实测训练性能选择 Metal 或 PyTorch。默认采用 FP32 前馈路径。

启用该选项时，反向会将上游梯度放大 4,096 倍后转为 FP16，梯度结果再还原尺度。它适用于关闭 MPS 自动混合精度、无外部损失缩放的训练。FP16 写入前的绝对值应在 65,504 以内，这也适用于放大后的上游梯度和乘过 GELU 导数的中间梯度。高阶求导使用可微的原生 FP32 重算。

在 Apple M5 的八层 TinyDecoder 全图编译训练中，四组开启和关闭该选项的配对都使用动态派发。64 步吞吐中位数从 15,569 提高到 21,676 token/s，墙钟与 GPU 事件的配对几何平均均提高 **39.25%**，最大验证 NLL 差为 9.87 × 10⁻⁷。两个独立种子的 400 步对照中，两组在相同检查点达到 NLL ≤ 2.50，计入编译和验证的达标时间按配对几何平均缩短 **19.08%**。

### 编译训练的 BF16 前馈选路

已有的 `Linear → GELU → Linear` 前馈可以通过 `GELUMLP.from_sequential` 接入 `compile_training`。转换复用原参数和优化器引用，保留检查点键。以下示例使用 M5 上的 BF16 自动混合精度训练。

```python
import torch
from forest_p.nn import GELUMLP, compile_training

model.ffn = GELUMLP.from_sequential(model.ffn)
with compile_training(model, optimizer) as forward:
    for inputs, targets in batches:
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=inputs.device.type, dtype=torch.bfloat16):
            loss = criterion(forward(inputs), targets)
        loss.backward()
        optimizer.step()
```

在已验证的 Apple M5 与 PyTorch 2.15.0 MPS 构建上，支持无偏置 `512 → 2048 → 512`、连续 BF16 激活 `[4, 512, 512]`、FP32 权重及一阶反向。选路要求激活和两份权重均启用梯度，且模型前向能由 `torch.compile` 捕获为完整图。在上述 BF16 自动混合精度和普通 AdamW 训练中，编排器根据优化器更新测量两种实现，将选择作为运行时输入传给编译图，并保存前向路径供反向使用。其他设备与输入沿用 PyTorch。退出编译训练作用域会移除该入口注册的优化器钩子。

两个种子的八层 TinyDecoder 各更新 560 步。两组共用 `TokenEmbedding` 和相同的批次。相对固定使用原生前馈，启用在线选路并在最终归一化前保留 FP32 残差和，计入准备后的整段墙钟吞吐提高 **2.45%**。16 次实际前馈路径切换均复用编译图，七个检查点的同种子验证损失一致。

### Apple M5 QKV 投影

`qkv_projection(x, weight)` 接受无偏置线性层的打包 QKV 权重 `[3D, D]`。前向调用 PyTorch 线性算子。M5 eager 训练对形状 `[16, 128, 256]` 的连续 FP32 输入及匹配权重，在输入与权重都需要梯度时，将两份梯度放到一次 Metal 派发中。其他形状、编译、自动混合精度和内核不可用时沿用 PyTorch。

### Apple M5 因果注意力

`packed_causal_attention(qkv)` 接收形状为 `[B, S, 3, H, D]` 的张量，其中第三维依次是查询、键和值。输出形状为 `[B, S, H, D]`。M5 内核接受连续 FP32 输入。头维度为 64 时，批量 16、4 个头支持 16 至 128 之间的 16 倍数序列长度。批量 1–4、8 个头支持序列长度 512。

长度 16–112 共用同一融合内核，每个 Metal 线程组处理 16 个查询及对应的全部因果键。长度 128 的融合内核每组处理 32 个查询。两者均在一次前向派发中完成缩放点积、因果 softmax 和对 V 的加权求和，保存概率矩阵以便反向分两次派发计算 Q、K、V 的梯度。

在长度 512、批量 4、8 个头、头维度 64 的连续 FP32 训练输入上，选用 Metal 路径时，专用内核在一次前向派发中完成缩放点积、因果 softmax 和对 V 的加权求和，以两次反向派发计算 Q、K、V 梯度。其他受支持的长度 512 批量、无梯度计算及专用内核不可用时，沿用通用 32 token 分块。Apple M5 上用相同初值和数据做四组八层解码器的编译训练配对，固定派发以隔离算子差异。每组计时 64 次完整更新，候选在墙钟与 GPU 事件上均平均提高 **2.54%**，最大配对验证 NLL 差为 2.19 × 10⁻⁸。

头维度为 16 时，独立的 Metal 内核支持批量 1–32、4 个头及序列长度 32、48、64。每种长度在首次使用时独立编译。同一次前向派发完成缩放点积、因果 softmax 和对 V 的加权求和，保存概率供两次反向派发使用。

头维度 64、长度 128 的融合内核不可用时，优先使用通用的 32 token 分块 Metal 内核。其余情况下，适用的内核不可用、输入不符合上述条件或启用 MPS 自动混合精度时，使用 PyTorch 缩放点积注意力（SDPA）。所有实现使用因果掩码和零 dropout。

## 训练步动态编排

模型接入 forest-p 算子后，普通 PyTorch 训练循环会自动学习可用实现的耗时。标准优化器的第一次更新用于识别设备和训练会话。之后，框架在相同设备、相同输入规模上比较经过资格检查的融合实现与原生实现，保持原来的参数、自动求导及优化器更新次数。以下示例中的模型已接入 forest-p 算子。

```python
import forest_p
from torch.nn import functional as F

for inputs, targets in loader:
    inputs, targets = inputs.to(forest_p.device), targets.to(forest_p.device)
    optimizer.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(inputs), targets)
    loss.backward()
    optimizer.step()

print(forest_p.training_report(optimizer))
```

框架每次比较一种算子，其余算子保持当前选择。在支持的 eager 序列训练中，首次比较先跑候选再跑当前实现，并用 GPU 事件计时。预热后颠倒顺序，对完整更新计时。两次分别计算候选与当前实现的耗时比。若两次都慢至少 10%，或两次都慢至少 5% 且两个耗时比相差不超过较小值的 5%，便提前保留当前实现。两次均慢至少 5% 但幅度不一致时，还可复用最近 32 次更新内比较其他算子时测得的整步基准，要求形状和当前选择相同。只有两次当前实现的整步耗时相差不超过 5%，且暖后候选比其中较慢者还慢至少 5%，才提前结束。首用事件在已有的暖后同步结束时读回。事件不可用时，按预热后的完整更新继续比较。最多比较四对。候选至少赢三对、耗时比中位数不超过 0.98 且累计耗时更短，才会改选。已无法取得三胜时结束本轮。

稳定运行时每八次更新观测一个设备窗口。连续两窗比基线慢至少 20% 会触发提前复评。慢候选在监测正常时最迟于 1,024 次同负载更新后重新进入队列，监测中断时恢复常规间隔。若相同形状下的梯度需求、权重或调用结构改变，编排立即结束跨结构采样，重新预热并用新负载比较。若首次比较仍保留原实现，经过 16 次本地访问后再排队确认一次。

在单设备 eager 训练中，校准计时从首个符合条件的算子到成功的优化器更新结束。状态按优化器及首个可调算子的形状、类型区分，再校验每对训练步内各候选的调用情况。报告保留决策、原始毫秒数和提前停止原因。CPU、没有等价候选的输入，以及显式设置 `enabled=False` 的算子沿用既有实现。PyTorch 2.7–2.13 的编译图使用静态规则，从 2.14 起单设备编译图也可按上下文选路，编译训练的候选区间以相邻成功更新为边界。使用闭包的优化器更新、跨设备优化器以及无法归属的步骤跳过自动校准。需要自定义训练步边界的循环仍可使用 `TrainingOrchestrator.step()`。

在变长 eager 训练中，框架仍按精确形状保存选择。当两个长度相差至多一倍，且批量、精度、参与求导的输入和权重、可调算子的调用情况及内核分支相同时，后出现的长度可以复用近期直接测得的选择。三维序列输入还须具有相同的特征宽度。五维打包注意力按头数、头维和 QKV 是否需要梯度匹配，长度 16–112 可以在同一短序列内核内复用，长度 128 和 512 各自独立。来源须有直接配对计时，其他算子的选择也须一致。报告中的 `neighbor` 会列出来源长度及其计时证据。没有明确证据时，低频长度最多等待自身累计 32 次更新再开始排队实测。当来源长度上的候选每对都慢至少 5%，或来源已经实测并改选时，借用后的本地复评最迟在接收长度再出现 64 次时进入队列。如果两种先后顺序的有效观测都支持保留当前实现、相对候选的耗时节省中位数达到 2%，可以仅为同一选择暂缓试探，最多延后 48 次本地访问。报告以 `hold_only` 标记这种复用。如果两个顺序均未显示候选快过切换门槛、候选耗时比的中位数至少为 1.01 且累计更慢，也可为相同选择暂缓试探，最长 32 次本地访问。连续出现 3 次、调用结构改变或设备监测到负载变慢，都会提前安排本地比较。

### M5 变长训练结果

在 Apple M5、PyTorch 2.15.0 上，四层 TinyDecoder（321 万参数、FP32 eager）用自然变长的 Tiny Shakespeare 台词训练。12 个种子各跑 384 步，各配置使用相同的初始权重和批次。两边均使用融合 AdamW。表中吞吐为整段有效预测字符数除以训练时间，包含取数、试探和参数更新。

| 配置 | 吞吐中位数（有效 token/s） | 台词验证损失中位数（nats/字符） |
| --- | ---: | ---: |
| 原生 PyTorch | 58,163 | 2.380876923 |
| forest-p 固定派发 | 97,592 | 2.380876914 |
| forest-p 默认在线编排 | 97,894 | 2.380876902 |

默认 forest-p 相对原生 PyTorch 的整段吞吐提高 **70.33%**，按种子配对的 95% 区间为 **[68.06%, 72.76%]**，台词验证损失最大配对差小于 2.63 × 10⁻⁸ nats/字符。归一化单独对照中，在注意力输入和模型输出使用独立 RMSNorm，使整段吞吐提高 18.42% [14.64%, 23.15%]。

单看编排，普通训练中在线相对固定派发为 **+0.83% [−1.63%, +3.71%]**，4,608 步中有 370 步试探、0 次改选。另一组逐步匹配 GPU 事件和同步位置，在线相对固定为 **−1.92% [−5.87%, +1.69%]**，试探 379 步、0 次改选。两项对照都未测得稳定的选路增益。这些数据适用于这台 M5 和该模型。

安装训练适配层后，在 M5 源码目录运行以下命令。第一项训练对照给两组显式指定融合 AdamW，第二项使用 forest-p 的 AdamW 工厂，分别运行在线捕获、同路径重放和固定派发。每次复测使用新的输出目录。

```sh
python benchmarks/train.py prepare --data .training/tiny-shakespeare.txt
python benchmarks/compare_orchestration.py --native-baseline --device mps --variable-length --adamw fused --steps 384 --tail-steps 64 --pairs 12 --seed 101 --data .training/tiny-shakespeare.txt --output .training/m5-native-fused
python benchmarks/compare_orchestration.py --matched-events --indexed-trace --verify-hooks --device mps --variable-length --adamw forest-p --steps 384 --tail-steps 64 --pairs 12 --seed 101 --data .training/tiny-shakespeare.txt --output .training/m5-matched
```

### Apple M5 的 MLX 对照

同一 TinyDecoder、初始参数、训练批次和 AdamW 配置在 PyTorch 2.15.0 与 MLX 0.32.5 上对照。各配置用四个种子，每组预热 12 步并计时 64 次更新。下表为严格 FP32 编译训练，有效 token/s 按四个种子取中位数。

| 模型 | 原生 PyTorch | forest-p | Apple MLX | forest-p 相对 PyTorch | forest-p 相对 MLX |
| --- | ---: | ---: | ---: | ---: | ---: |
| 四层，批量 16、长度 128、宽度 256 | 108,608 | 80,621 | 98,600 | −27.48% | −20.11% |
| 八层，批量 4、长度 512、宽度 512 | 14,689 | 15,568 | 14,213 | +5.37% | +8.92% |

相对变化按种子配对计算，验证损失最大差为 5.65 × 10⁻⁷。MLX 默认允许部分 FP32 运算使用较低精度，其单独对照中，四层 forest-p eager 达到 130,688 token/s，比默认 MLX 编译快 **2.10%**。八层 forest-p 编译达到 15,565 token/s，比默认 MLX 编译慢 **31.69%**。这组默认精度对照的固定步数验证损失差不超过 1.07 × 10⁻⁴。两组均为这台 M5 的固定形状与固定更新预算结果。

在独立的八层模型 400 步对照中，从首次更新起计入编译和同一 FP32 验证，原生 PyTorch BF16 用时 49.80–49.89 秒，forest-p BF16 用时 52.90–53.03 秒，默认精度的 MLX 用时 56.33–56.66 秒，forest-p 局部 FP16 前馈用时 57.83–58.30 秒。两种子所有配置均达到 NLL ≤ 2.50，400 步内均未达到 2.40。

### Windows 单卡 CUDA 训练结果

在 Windows 11、RTX 4080 和 PyTorch 2.10.0+cu128 上，首轮 CUDA 扩展将四层 TinyDecoder 的残差加法与 RMSNorm 融合。模型使用固定长度 128、批量 16、FP32 参数和融合 AdamW。两种精度分别运行六对种子，每组训练 1,000 步。结果按同一种子配对，方括号为 95% 区间。

| 激活精度 | 原生 → forest-p 稳态有效 token/s（中位数） | 吞吐变化 | 达到验证损失 ≤ 2.50 的时间节省 |
| --- | ---: | ---: | ---: |
| BF16 | 333,114 → 362,375 | +10.01% [+6.30%, +13.95%] | +2.29% [+1.61%, +3.02%] |
| FP32 | 540,786 → 533,850 | −3.11% [−5.91%, −0.22%] | −0.57% [−2.08%, +0.86%] |

每对训练都在相同更新步达到目标。BF16 的吞吐与达标时间均有改善，FP32 的稳态吞吐下降。这组结果属于首轮 Windows 单卡实现。

## AdamW

`forest_p.optim.adamw` 默认返回标准的 `torch.optim.AdamW`。构造时按各参数组的设备、精度、张量数量和大小选择实现。在已注册 MPS 融合内核的 PyTorch 构建中，符合已测条件的 M5 稠密 FP32 参数组可启用融合更新。自动选中的参数组遇到非连续梯度、延迟取负视图或从检查点恢复的不兼容历史矩时，会在更新前切回原生默认实现。显式传入的 `fused` 和 `foreach` 优先，CPU 和 CUDA 使用 PyTorch 的默认选择。学习率调度、参数组和检查点可使用原有接口。

```python
from forest_p.optim import adamw

optimizer = adamw(model.parameters(), lr=3e-4)
```

### Apple M5 的直接更新

`mps_direct=True` 为已验证的 Apple M5 和 PyTorch 2.15.0 MPS 构建启用独立 Metal 更新。该路径覆盖八层 TinyDecoder 的单组连续 FP32 参数布局，使用学习率 `3e-4`、`betas=(0.9, 0.999)`、权重衰减 `0.01` 和 `eps=1e-8`。

```python
optimizer = adamw(model.parameters(), lr=3e-4, fused=True, mps_direct=True)
```

Metal 按参数张量计算偏差修正，直接更新 FP32 参数和动量缓冲。优化器沿用 PyTorch 的钩子和 `state_dict`。参数布局、梯度、优化器选项或运行环境超出已验证条件时，使用 PyTorch 的优化器实现。

在同一八层 TinyDecoder 的 BF16 编译训练中，两个新种子各更新 560 步。相对 PyTorch 融合 AdamW，直接更新的整段墙钟吞吐提高 **3.33%**，含准备和首次编译。七个检查点的模型及优化器状态逐位一致，验证损失相同。两种优化器也通过了交换检查点后的单步续训对照。

直接 AdamW 可与 `compile_training` 的前馈在线选路同时使用。八层 TinyDecoder 的四配置对照中，两组种子各训练 560 步，四个配置共用词嵌入和最终归一化前的 FP32 残差和。相对固定原生前馈加 PyTorch 融合 AdamW，单独开启前馈选路提高 **2.39%**，单独使用直接 AdamW 提高 **3.59%**，同时启用提高 **6.73%**。口径为计入准备和首次编译的墙钟吞吐。各组七个检查点的模型和优化器状态逐位一致，验证损失相同。

直接 AdamW 的分批更新共用两条 Metal 管线。在两种实现均首次编译着色器的对照中，首个优化器更新的墙钟中位数由 **516.63 ms** 降至 **206.95 ms**。使用同一前馈和 AdamW 组合做两组 80 步实训，计入准备和首次编译的吞吐再提高 **3.41%**，第 80 步训练状态和验证损失一致。

当前的标量管线先绑定对应的步数张量，再通过同一段代码计算偏差修正。在两组 80 步对照中，相对原先的共用管线实现，整模型首次更新配对节省的中位数为 **125 ms**，计入准备的吞吐提高 **1.90%**，两个配对的模型和优化器状态逐位一致。

## 分布式训练与作业执行

**集群设备池。** 每台参与主机调用一次 `forest_p.cluster.launch`。启动器登记该主机的 CPU、每张对 PyTorch 可见的 CUDA GPU 和可用的 MPS 设备。各主机确认同一份清单后，为每个 GPU 和该主机的 CPU 启动训练进程。CPU 默认使用一个可多线程的进程，每张 CUDA 卡使用自己的本机序号。各工作进程具有独立的本地和全局 rank。本次作业在启动时确定成员。

下面的脚本可以直接在单机运行。多机运行时，各主机使用相同的 `NUM_NODES`、`MASTER_ADDR`、`MASTER_PORT` 和本轮独有的 `RUN_ID`，分别设置从零开始的 `NODE_RANK`。`MASTER_ADDR` 指向所有成员可达的第 0 台主机。所有设备使用同一全局批次顺序，回调只加载分给本设备的区间。

已有 PyTorch `TCPStore` 的应用也可以在各主机调用 `launch(..., store=store)` 并省略 `master_addr` 和 `master_port`。全局 rank 0 负责更新优化器，Store 可以运行在另一台参与主机上。运行 Store 的进程需要持有服务，直到各主机的启动器都完成。该位置决定哪些设备需要通过网络读写同步消息。

worker 异常退出时，启动器停止本机的其余 worker。由框架托管 TCPStore 时，服务端会给其他启动器留出读取原始错误的时间，收到回执即可关闭服务。这个等待仅在故障退出时发生，最长为 5 秒，作业配置了更短超时时按该超时执行。

各训练进程在初始化时自动协商权重应用确认协议。所有进程都支持时，接收端每步应用权重后向 Store 写入单字节成功确认，避免部分 TCPStore 实现读取空值时的额外等待。混合版本集群沿用原有协议。权重应用失败时，各进程收到错误并终止本次训练。

```python
import os
import torch
from forest_p.cluster import launch


def train(ctx):
    model = torch.nn.Linear(8, 1).to(ctx.device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01) if ctx.rank == 0 else None
    trainer = ctx.trainer(model, optimizer)
    data = torch.Generator().manual_seed(17)
    try:
        if ctx.rank == 0:
            print([(r.rank, r.host, r.device) for r in ctx.devices])
        for _ in range(10):
            x = torch.randn(64, 8, generator=data)
            y = x.sum(dim=1, keepdim=True)

            def loss(start, stop):
                output = model(x[start:stop].to(ctx.device))
                return (output - y[start:stop].to(ctx.device)).square().mean()

            step = trainer.step(len(x), loss)
            if ctx.rank == 0:
                print(step["allocations"], step["times_s"], step["loss"])
    finally:
        trainer.close()


if __name__ == "__main__":
    port = os.getenv("MASTER_PORT")
    launch(train, node_rank=int(os.getenv("NODE_RANK", "0")),
           num_nodes=int(os.getenv("NUM_NODES", "1")),
           master_addr=os.getenv("MASTER_ADDR"), master_port=int(port) if port else None,
           prefix=os.environ.get("RUN_ID", "linear-example"))
```

训练器按所有设备近期实测的前向与反向耗时直接调整下一批的样本数，主机之间的份额也随之变化。全局批量足够时，每个设备至少处理一个样本。批量小于设备数时，训练器按步轮换，未获分片的设备仍参加同步。所有进程按实际样本数归并梯度，rank 0 执行一次更新并同步权重。已经自行启动各设备进程的应用也可向 `forest_p.hybrid.HybridTrainer` 传入全局 rank、设备总数、Store 和作业前缀。

至少三个设备参与的动态多节点训练中，所有工作进程确认支持且提供微批上限时，训练器会用可比的前反向计时识别个别设备的异常降速。下一步给该设备一个实际训练样本，其余设备分担剩余样本。训练器根据该步计时恢复份额或采用刚测得的降速速率。持续降速的设备随后出现恢复迹象时，全员支持新版的训练器会用普通派发得到的完整微批确认恢复，再提高该设备的速率估计。计算回调须支持单个样本。

每个进程先将模型放到自己的设备。只有 rank 0 需要创建优化器，其他 rank 可以传入 `None`。梯度按 FP32 汇总，各副本随后应用 rank 0 更新后的参数和注册缓冲区。依赖全批次统计量的损失和归一化层需要自行实现跨分片统计。训练报告列出每步分配、各设备用时和实际样本总数。

macOS 和 Linux 的多主机启动器在原绑定地址上优先启用原生 libuv TCPStore。缺少 libuv 或版本尚不能接管监听套接字时，会在同一地址按剩余启动时限使用 legacy Store。服务端后端由启动它的节点报告，通过成员握手传给各工作进程。

在启动器托管的 libuv Store 上，分组动态训练可同时根据计算耗时和梯度上传耗时派发样本。适用条件包括一至两个远端主机组、全员支持、各进程明确设置微批上限，以及 1–128 MiB 的完整原始 FP32 梯度。代表进程按需采样本步上传，在全员应用确认后才把样本用于后续训练。1–64 MiB 的双远端快速链路降低采样频率，根端发现梯度接收等待升高时请求补采。超过 64 MiB 时，通信预算来自发送端确认，并按实际报文字节设定快链路门槛。首帧接近慢速门槛时，代表进程在第二步复核一次，根端仍需两次相邻慢回执来确认这次启动减载。减载会给每个进程保留至多一个微批的样本下限，链路恢复后回到普通派发。生成上传时间预算的步骤会在 `uplink_dispatch` 中记录各组预算、普通方案和是否采用调整。

在 Store 位于远端组的双主机 FP32 训练中，根也可根据完整梯度的后台读取调整分片。实际清单请求、正文读取和根组就绪使用同一时钟。连续观测确认提前接收有机会缩短梯度等待时，分片预算计入接收侧的延迟，并保留每个设备的样本下限。接收恢复或观测失效时撤销这项预算。`gradient_read_budget` 记录获得接收预算的观测步和秒数，`uplink_dispatch` 记录原方案和实际调整。

根主机组持有完整梯度且原始 FP32 正文超过 64 MiB 时，原生 TCPStore 路径在接收期间分批归并远端梯度，按原主机顺序累加，并在所有分片及报文通过核对后更新优化器。根主机组的梯度掩码不完整时沿用常规归并。训练报告的 `transport.streamed_gradient_groups` 记录当步完成分块归并的远端组数。

当所有进程支持动态调整微批上限时，已确认的样本区间在本地上限下调或取消后仍可执行。各进程用本步的上限切分自己的区间，并把当前上限和耗时用于后续派发。各进程仍需对全局批量以及用于选取分片方案的序列长度达成一致。

动态训练由一个 Apple M5 根进程和三个 CPU 工作者共同执行时，如果全员支持，为 `HybridTrainer.step` 提供各自的微批上限，并对当前及下一步序列长度达成一致，训练器会优先复用该长度下实际执行过的 M5 微批宽度。可用的调整最多重新分配四个样本，且各设备的微批次数不会增加。链路受限时，这项微调仅在根主机组内移动样本，保持各组的样本总数。

根主机组含 Apple M5 的动态分组训练可协商先按已确认的上行耗时求解分片，再在样本下限、预计最晚梯度到达时间和各设备已确认的微批上限内搜索最近的已测 M5 宽度。相邻两步的已确认耗时足以估计首次执行尾微批的成本时，调度器可将部分估值用于复用已经执行过的 M5 宽度。调整只在根主机组内移动样本，并保留同组其他设备的到达边界。下一批的序列长度与预测不同时，沿用上行求解得出的分片。工作进程用当前微批上限执行各自已确认的区间。

使用 FP32 梯度调度时，全员支持的训练作业还能根据连续稳定的权重应用确认时间识别新出现的上行延迟。三个主机组中，若慢端由 M5 GPU 与 CPU 组成，且各进程提供一致的下一批序列长度和该长度上完整 M5 微批的执行记录，训练器可把 M5 分片收齐为一个微批，并在预计可提前完成上传时把同组 CPU 的部分样本移到快端。各设备仍至少处理一个样本。启用调整时，`uplink_dispatch` 会记录 `common_ack_tail_s` 和适用的 `cap_tail`。成功协商 BF16 梯度的作业使用下文的表示感知调度。

在一台 M5 上，用一个 GPU 进程和三个 CPU 进程运行 16 步 TinyDecoder，并在本机按方向限速。两组种子中，三个逻辑主机的交叉慢链路和两个逻辑主机的上下行同慢链路都提前一步改派。首次调整步的配对吞吐几何平均分别提高 8.57% 和 8.50%，整段分别提高 0.57% 和 0.99%。两种场景转回快链路后均恢复普通派发，只有下行慢或两方向都快的控制组未触发改派。四种场景的终点验证损失最大配对差为 2.38 × 10⁻⁷。

**可选 BF16 梯度传输。** 双主机分组训练可在所有进程上调用 `ctx.trainer(model, optimizer, approximate_gradients=True)`。这要求 NumPy、托管的原生 libuv Store、1–64 MiB 的完整稠密 FP32 梯度和明确的微批上限。确认上行链路持续较慢后，远端主机先以 FP32 汇总，再用 BF16 上传。训练器分别测量两种表示的实际开销来分配后续批次，并周期性发送完整 FP32 梯度重测链路。此选项会改变训练数值。未启用或不满足条件时沿用 FP32 传输。协商成功后，`gradient_wire` 记录各步的表示和有效负载，`gradient_budget` 记录适用步骤的通信预算。

**可选无损 FP32 梯度压缩。** 构建时设置 `FOREST_P_BUILD_EXACT_GRADIENT=1` 启用 CPython 指数位变换扩展。运行时自动检测系统 libzstd、Python 3.14 的标准库 Zstd 或可选的 `zstandard` 模块。在托管 libuv Store 的双主机动态训练中，两端代表均支持压缩、梯度布局完整且在 1–64 MiB 范围内、链路观测显示可获益时，框架会自动启用无损路径，并在归并前校验恢复的 FP32 字节。链路恢复或缺少兼容组件时沿用原始 FP32。`gradient_wire` 记录实际格式和载荷大小。

一台 Apple M5 上，使用一个 GPU 进程和三个 CPU 进程组成两个逻辑主机，模拟 18 MB/s 上行、下行不限速。两组配对 TinyDecoder 训练各跑 64 步，权重传输均保持精确。相对默认 FP32 上传，BF16 选项使整段训练吞吐的配对几何平均提高 **30.22%**，梯度有效负载减少 **28.12%**，验证损失的最大配对差为 2.98 × 10⁻⁷。该测量覆盖本机限速环境。

另一项使用 Ubuntu CPU 托管优化器，Apple M5 GPU 和 CPU 共同处理远端分片，经 Mac 的 Wi‑Fi 和 SSH 转发通信。两组配对 TinyDecoder 训练各跑 24 步，启用 BF16 后整段吞吐平均提高 **7.80%**，上行梯度载荷减少 **25.00%**，验证损失的最大配对差为 3.58 × 10⁻⁶。

当 Apple M5 GPU 担任根进程，同台 Mac 的 CPU 和另一台主机的 CPU 也参与训练时，保持精确权重并启用上述梯度选项即可协商使用根侧共享内存。三端确认同版协议且共享区可用后，Mac 的梯度和更新在本机交换，远端 CPU 通过 Store 上传梯度并接收完整 FP32 权重。自然 Wi-Fi 的两组配对中，梯度全程使用 FP32，训练窗吞吐平均提高 **3.74%**。在同一物理链路把 Ubuntu 上行限制为约 18 MB/s 的独立对照中，上行梯度载荷减少 **25.00%**，训练窗吞吐提高 **31.05%**，含启停的整作业吞吐提高 **19.57%**。基线均使用相同三个进程和相同工作量，通过 Store 分别通信。

同机双进程都能打开对方的共享内存时，符合 1–16 MiB 大小条件的梯度和权重通过共享区交换。Store 传送就绪通知和权重应用确认，读取者先复制到自己持有的内存。建槽失败时沿用原有 Store 传输。

Apple M5 担任 rank 0、使用 `AdamW(foreach=False, fused=False)` 且有至少三个进程或已建立同机双进程共享区时，训练器可将完整 FP32 梯度一次传入 MPS，再为每个参数生成独立梯度。逐 rank 同步在 CPU 按 rank 顺序整块加权，适用于 1–16 MiB 梯度。按主机分组同步使用已经归并好的 CPU 梯度，最小梯度大小为 285,712 字节，上限为 16 MiB。缺少所需 PyTorch 算子、分片为空、参数布局不匹配或临时缓冲分配失败时，训练器逐参数安装梯度。

多设备 eager 训练的 GPU 工作者使用本地前向和反向的原有同步计时比较可用算子，包含根 GPU 和没有本地优化器的 GPU。选路证据在权重应用确认后提交，配对使用相同的本地微批组合和实际调用结构。动态分片时，新布局连续完成三次有梯度更新后开始收集可配对观测。一个设备同一时间只进行一项比较，近期在相近分片上确认明显落后的候选可暂缓再次试用。所有工作进程支持时，训练器在非试探步骤继续更新已观测设备的常规分片速率，试探步仍报告实际耗时。GPU 上的 `trainer.report()["operator_routing"]` 提供该进程的比较、暂缓和决策记录。

Apple M5 上符合条件的 FP32 D16 因果注意力，可用两个等宽微批反序比较原生和 Metal 实现，复用步末同步读取本地 GPU 时间。两组观测均显示当前 Metal 实现明显更快时，本地提前完成初次比较，并按周期继续复评。证据不足时，编排恢复整片前反向计时。微批证据以 `microbatch_pairs` 出现在该布局的决策记录中。

自定义训练可在每台主机的 `forest_p.cluster.launch(...)` 调用中传入 `cpu_thread_budget=4`，由框架管理它启动的 Linux CPU 工作进程的算子内线程。`ctx.trainer(...).step(...)` 在有样本要计算时重新读取 CPU 亲和性。实际线程数受给定上限、父子进程原有的 PyTorch 线程数及可用逻辑 CPU 数共同约束。已有 OpenMP、MKL 等线程环境配置时，框架沿用应用设置。工作进程内的应用自行改变线程数后，框架将控制权交还应用。正常或异常退出时，仍由框架管理的线程数恢复为该工作进程进入时的值。

需要在同一主机上独立派发两路 CPU 样本时，可在该主机传入 `cpu_workers=2, cpu_thread_budget=8`。全员确认支持后，两路 CPU 工作者共享这台主机的线程预算，并各自报告实际处理的样本和计算耗时。在 Linux 上，启动器将有效 CPU 亲和掩码划给各工作进程，每个逻辑 CPU 只分给一个 CPU 工作者。支持同主机梯度归并时，跨机发送由该主机的代表进程完成。

单 CPU 工作者省略 `cpu_thread_budget` 时由应用管理线程数。多个 CPU 工作者默认按启动器的线程数和可用 CPU 分配预算。应用可在 `train(ctx)` 内按 `ctx.device.type == "cpu"` 调用 `torch.set_num_threads(n)`。多机动态训练中，各 rank 确认相同的节点布局并支持线程变化检测后，CPU worker 会读取前反向计算前后的实际线程数。如果两次读数相同，且与上一次有效计算的读数不同，训练器在该步完成后用刚测得的样本处理速度更新该 rank 的估计。单次调整限于前次估计的 ⅔ 到 1.5 倍，下一步据此分片。相关 rank 记录在该步的 `changed_cpu_teams` 中。常规步骤以及混用旧版本的作业继续按每步实际耗时平滑更新。

如果分给某个设备的样本超过它的显存或内存预算，该进程可调用 `trainer.step(len(global_batch), loss_for_slice, microbatch_size=16)`。上限按进程设置，可以为 CPU 和 GPU 选不同的大小。训练器在本机逐片反向，按每片的实际样本数加权。所有分片完成后才汇总梯度，每个全局批次做一次优化器更新。回调需返回分片内逐样本损失的均值。BatchNorm 或会在前向中修改状态的层会为每个微批分别更新其状态。

同机 CPU 与 GPU 各用一个进程时，训练器在启动时验证它们能否访问同一段共享内存。动态训练的首个非空批次超过 64 个样本时，两端交换本次微批上限。若 GPU 上限较大，且全局批量至少是两端上限之和的四倍，首批按上限比例分配，GPU 与 CPU 的初始权重比最高为 4∶1。随后各批次按实测前向、反向耗时更新份额。

同机 M5 与 CPU 的两个进程都支持首批微批对齐时，只要首个非空批次有至少两个样本，就先交换上限。若 GPU 上限大于 CPU 上限且不超过其四倍，按比例分配可从两端上限之和的两倍开始。如果把部分 CPU 样本移入 GPU 最后一个微批能省下至少一次 CPU 微批调用，且 GPU 分片相对按比例计算的样本数增幅不超过 1/8，训练器就填满该 GPU 微批。任一端未设置上限时仍按原有份额训练。

四层 TinyDecoder 的 M5 与 CPU 微批上限分别为 16 和 8。全局批量 64 时，首批分为 48／16，批量 512 时分为 352／160。与原先的 32／32 和 341／171 相比，独立两种子的六步训练吞吐分别提高 2.54% 和 5.18%，24 步分别提高 1.88% 和 2.04%。计入进程启动、数据载入及验证后，批量 64 的六步作业总耗时略有增加。RTX 4080 与 Windows CPU 在微批上限 32／8、全局批量 512 时首批分为 410／102。与首批均分相比，四个种子的六步吞吐提高 67.47%，这组计时包含训练器构造和末步同步。

同机 M5 与 CPU 还有一步微批对齐。两个进程都提供上限时，训练器可在速率分配的基础上调整下一批的分界，减少不足一个微批的尾片。`trainer.report()["microbatch_alignment"]` 表示该会话是否支持这种分配。

对于逐样本计算、最后取平均的序列损失，可以调用 `trainer.step(batch_size, loss, microbatch_size=16, sequence_length=tokens.shape[1])`。这里的 `tokens` 是传入模型的输入张量，序列长度对应补齐后的输入。Apple M5 工作进程会记录同一序列长度最近执行过的微批大小。若最后一个微批的大小近期未执行过，训练器可把最后两个微批重分为两个已执行过的大小。各设备处理的样本、微批调用次数和微批上限保持一致。仅当改变微批边界对损失、梯度和模型状态的影响限于浮点舍入时提供此参数。使用批次统计或依赖微批边界的回调应省略它。

一个 M5 GPU 与两个 CPU 进程共同动态训练时，如果各 rank 已知下一批补齐后的长度，可在上述调用中同时传入 `next_sequence_length=next_tokens.shape[1]`。全员支持时，各设备可以使用不同的微批上限，集群也可以加入一张 CUDA GPU。训练器根据实际执行过的 M5 微批大小自动决定下一批是否最多改派四个样本。按预告的微批上限，M5 的微批调用次数保持一致，其余设备的调用次数最多维持原数。全员支持上限变更时，各进程按当前本地上限执行已确认的样本区间，即使上一批所有进程使用相同的上限。下一批的全局样本数或序列长度与预告不符时，训练器按当前输入重新分配。各进程选出的完整分片不一致时，该步在更新参数前终止。

本机 M5 GPU 加两个 CPU 进程的四对变长 TinyDecoder 训练中，提供下一批长度后，整段训练吞吐的配对几何平均提高 20.81%，计入启动、验证和退出后提高 5.99%。此前已见的序列长度中，执行了新微批大小的步数由 62 降至 12，配对验证损失最大差为 2.38×10⁻⁷。两对训练期间切换了一个 CPU 进程的线程数。物理跨机收益待验证。

在一台 Mac 上用 M5 GPU 和两个 CPU 工作进程复放四组 TinyDecoder 分片时，重排发生在 96 步中的 19 步。正式训练接口的吞吐几何平均提高 9.13%，计入进程启动和退出后提高 2.06%，配对验证损失最大差为 2.38×10⁻⁷。此对照固定了每步各设备的样本数，用于隔离微批边界的影响。

在四层 TinyDecoder 上，MPS 和 CPU 的微批上限分别为 16 和 8。与仅按实测速率分配相比，四个种子的整段训练吞吐在全局批量 64 和 512 时分别提高 11.02% 和 2.35%。从正式源码导入后，两个新种子的配对增幅分别为 10.65% 和 2.49%，验证损失逐对相同。Windows RTX 4080 与 CPU 继续使用速率分配。相同候选在 Windows 的批量 64 下慢了 3.86%，批量 512 下快了 7.42%。

微批上限也能用于控制显存。Windows 同机混合训练中，每步给 RTX 4080 和 CPU 各分 128 个样本，固定 CPU 微批上限为 8。将 GPU 微批上限从 128 调为 32，三个种子测得的 PyTorch 活跃显存峰值均从 1,159.7 MiB 降到 342.7 MiB。配对吞吐变化为 +3.66%，95% 区间为 −0.33% 至 +9.96%，尚未确认速度收益。

三个或更多进程参与且模型参数和缓冲区合计至少 285,712 字节时，训练器会自动探测哪些进程可以互访同一段操作系统共享内存。能互访的远端进程先在本机汇总梯度，每次更新后共同下载一份权重。如果某组只能单向访问，或有成员未能建立训练所需的共享区，该组各进程分别通过 Store 通信。所有进程都支持按组回退时，其他通过双向验证的组继续共享。小模型、同机训练或没有可共享的远端组时沿用逐进程通信。

在采用 CPython 3.10–3.12 的 Linux 上，共享区由创建它的训练进程负责分配和回收。读取进程先核对 `/dev/shm` 中的名称、文件类型、所有者和权限，再建立只读映射。双方验证共享区内的随机标记后才交换训练数据。读取进程可以独立退出。容器使用不同的共享内存命名空间、系统无法建立映射，或对端给出的共享区信息未通过验证时，受影响的进程会通过 Store 通信。

双主机三进程分组中，远端两个进程可通过受权限保护的 Unix 域套接字交换本机就绪通知。启用前，两端验证共享内存、套接字端点和操作系统用户身份。模型与梯度数据走共享内存，应用确认走全局 Store。系统或集群成员未能完成协商时，就绪通知由 Store 传递。

跨节点同步时，训练器会在启动握手中确认每个进程使用的 Store 能接受的单值大小。各端都支持时，至少 1 MiB、加上消息头后不超过 4 MiB 的数值载荷可一次写入、读取和回收。主机分组训练对组间梯度和原始权重使用这一路径。逐进程训练根据已确认的节点布局，对远端梯度和全体共读的权重使用该路径。小帧、较大的分块帧和已有的权重压缩协议沿用各自的发送方式。

使用托管 TCPStore 时，各节点可统一设置 `launch(..., master_addr=store_address, master_port=port, store_node_rank=1)`，由节点 1 在指定地址监听。默认由节点 0 监听。设备 rank 按节点和设备顺序分配，实际监听节点负责协调退出并证明服务端后端。

使用调用方创建的 TCPStore 时，各节点通过 `launch(..., store=store, store_node_rank=1)` 声明现有监听位置，调用方应保持监听进程存活，直到所有 `launch` 返回。全员同意且 Store 节点的代表位于优化器根之外时，由 Store 所在组回收已读完的梯度和权重数据键。全员支持委托控制键时，根收齐权重应用确认及读取回执后发出授权，由 Store 所在组一并清理。符合条件的托管 libuv 作业可以同时采样上传确认并委托回收。根工作进程返回前清理最后一批已确认的键。Store 与优化器根同组或协商未通过时，训练器即时回收数据键。

主机代表交换至少 4 MiB、长度可按四字节分组的权重及缓冲区时，可以协商无损差分。远端代表测量已发布数据块的实际下载速度，通过下一次梯度消息回报。各端支持且提供近期有效测量，其中至少一个不高于 24 MB/s 时，发送端可基于上一份全组已确认的状态对整个差分做 RLE。对于少量权重变化的模型，也可仅对变化的 4 KiB 块编码。在较快链路上，稀疏方案的预计最迟完成时间须优于原始传输才会启用。预算计入发送端编码和接收端解码。接收端核对前驱和还原后的完整状态。连续使用压缩时，每隔八步用完整帧重测链路。梯度按 FP32 汇总。每步的 `weight_wire` 记录有效负载字节数和选择依据。

在由 MPS 优化器进程、同机 CPU 和远端 CPU 组成的动态训练中，框架可在托管的原生 libuv TCPStore 上自动协商根侧共享内存。当 FP32 梯度和模型状态分别大于 64 MiB、且不超过 128 MiB 时，三端确认协议、模型布局和共享区后，根侧在本机归并，远端上传完整 FP32 梯度。优化器端具备 NumPy 时可按实测下行成本选择无损差分。远端可用 Python 标准库还原差分。安装通过 `FOREST_P_BUILD_EXACT_GRADIENT=1` 构建的可选 CPython 扩展后，接收端可自动使用原生变换应用解压后的权重差分。在应用确认前校验基准和还原结果的 SHA-256。其他分组继续使用原有编解码能力，选择完整权重或受支持的压缩格式。

在此布局中，两端代表都具备可选的原生变换和 Zstd 时，可自动使用 4 MiB 分块整数差分压缩权重。训练器用已确认的完整权重下载估计链路成本，并以两个实际编码块和独立的解码计时判断收益。编码结果达到收益门槛才发布。发送端逐块组装 Store 数据，接收端按块解码并校验前驱和还原结果。普通 CPU 张量直接从已校验的接收缓冲复制参数。完整权重定期重测链路，每步选路可在 `weight_wire` 中查看。

在原生 libuv TCPStore 上，两台主机各有两个工作进程时，若各进程确认了同版协议和主机共享内存，且两端代表都具备原生变换与 Zstd，超过 64 MiB 且不超过 128 MiB 的 FP32 状态也可启用分块下行。远端代表接收并解码一次，经本机共享内存向同组进程发布完整权重。全员确认应用后，代表才保留该版本作为下一步差分前驱。条件不满足时继续使用原有传输路径。

多主机作业的模型状态达到 1 MiB 时，若全员确认初始化共享协议且同机进程验证了共享槽，每个已验证的组由代表读取一份初始权重，再交给本机的其他进程。每个进程仍需确认自己已应用相同的初始状态。旧版进程加入或共享映射失败时，受影响的进程通过 Store 读取初始权重。

四进程大帧布局可复用已经由全员确认的初始权重，作为首次更新的无损差分前驱。两台主机的代表核对相同摘要后，根进程根据初始化读取速率和实际分块编码成本决定是否发送差分。初始引用在首步应用确认后释放。缺少有效速率、前驱不一致或预计收益不足时发送完整权重。后续通过已确认的帧更新链路估计，并定期用完整帧重新测速。

主机内共享槽中的权重达到 4 MiB 时，普通 CPU 跟随进程可直接读取该槽并复制到模型张量，在发出应用确认前释放视图。使用张量子类、自定义复制或派发的工作进程采用独立缓冲。

四进程分组使用大帧无损分块下行时，远端代表核对首块和差分前驱后，按最多八个 1 MiB 分片一批读取。在解码当前批次时，后台工作线程可通过现有 Store 连接预读下一批。远端代表收尾预读并核对完整权重摘要后，再发布共享权重。

在前述三进程分组中，两端代表具备无损梯度编解码能力且全组确认同版协议时，训练器会自动在原始 FP32 上行和分块无损上行之间选择。远端以 4 MiB 块编码并提前发送，根端可边接收边还原和归并。训练器用试探前后的原始梯度，比较梯度就绪时间和全组应用确认耗时。下一步选路在本步确认成功后生效。缺少扩展、协议版本不同或观测条件不满足时，沿用原始 FP32 上行。训练结果中的 `gradient_selection` 记录协商后的选路依据，实际压缩时由 `gradient_wire` 记录正文大小。

从压缩回到原始 FP32 时，根端可用两次近期的实测等待安排首步分片，并让远端发送一个完整梯度以重新测量链路。分片求解器根据通信预算和各设备的计算耗时判断是否改派。`gradient_budget` 记录过渡分片的预算及其来源。

分组代表通过原生 TCPStore 接收分块权重时，先读取发布清单和首块，再按最多四块一批读取余下数据，并按帧顺序校验和解码。其他 Store 使用逐块读取。

根进程通过原生 TCPStore 接收分组梯度时，读到分块清单后按四块一批拉取数据。末尾只剩一块时并入上一批，单批最多五块。梯度按原块顺序还原并归并，混合版本使用相同的报文。

双主机分组训练可以根据实际正文读取耗时启用梯度预取。连续两次已提交步骤的正文读取耗时达到 12 毫秒后，根进程使用独立的 Store 连接，在本机前反向期间读取远端梯度。连续两次读取耗时不超过 7 毫秒或缺少有效观测时，恢复同步批读。独立连接不可用或读取出错时，根进程沿用原连接读取。

**可选慢链路无损权重编码。** 安装了 Rice 扩展的两主机分组训练中，各 rank 确认同版编码和应用确认协议后，训练器可对 4–64 MiB 的小端 FP32 权重使用按指数选参数的 Rice 差分。根进程先用已经获全组确认的普通无损帧估计参数。近期传输的有效速率不超过 3.5 MB/s，且计入编解码后预计能省时，才发送更小的 Rice 帧。Store 位于接收组时，预算可计入已经由两次原始帧确认的根端发布耗时，两段按串行传输计算。接收端核对前驱和还原后的 SHA-256。缺少扩展、存在混用旧版本或观测条件变化时，训练器继续使用普通精确传输。开头和周期性完整帧仍由原有规则决定。每步的 `weight_wire` 会记录传输模式和比较依据。

在源码根目录构建该可选 CPU 扩展。macOS 使用 Clang，Linux 使用 GCC 或 Clang，Windows 使用配置好 MSVC 的开发者 PowerShell。构建使用 CPython 本机 ABI，可以与现有可选 CUDA 构建独立启用。CPU 扩展的构建只需要 CPython 头文件和 C 编译器。训练继续使用已有的 PyTorch 和 NumPy。

```sh
# macOS / Linux
FOREST_P_BUILD_RICE=1 python -m pip install .
```

```powershell
# Windows
$env:FOREST_P_BUILD_RICE = "1"
python -m pip install .
Remove-Item Env:FOREST_P_BUILD_RICE
```

已在 Apple M5 与 Ubuntu x86-64 上验证原生编码及逐位还原。用一个 M5 GPU 进程和两个 CPU 进程联合训练同一个 TinyDecoder 时，自然 Wi‑Fi 走普通精确传输。沿同一实体路径把下行限为约 3 MB/s 后，Rice 使两组配对的整段训练吞吐平均提高 **5.76%**，权重载荷减少 **4.54%–4.55%**，验证损失的最大配对差为 2.38 × 10⁻⁷。Windows 的原生扩展构建与训练待实测。

默认权重传输保持精确。接受近似权重的分组训练可以在所有 rank 上使用 `ctx.trainer(model, optimizer, approximate_weights=True)`。该路径要求 NumPy、4–16 MiB 的独立连续 FP32 参数、无注册缓冲区，以及符合条件的 AdamW。当近期下行观测显示节省的传输时间大于编解码成本，框架用带误差反馈的分块 INT8 编码权重更新。所有 rank 应用并确认同一份重建权重，后续计算使用这份近似权重。AdamW 状态和梯度汇总保持 FP32。

根进程额外保存一份 FP32 误差向量，并使用 CPU 临时缓冲区。全员支持和启用后才会选择 INT8。链路变快、缺少近期测量或参数更新资格变化时，训练器可恢复普通传输。传回的全量权重可能包含已累计的误差反馈。新建会话从检查点加载权重和优化器状态，并重新建立误差反馈。

分组多节点训练也可利用已确认的初始权重编码首步更新。当前支持 4–64 MiB 的纯 FP32 状态和新建的 AdamW（各组学习率 0.0003，权重衰减 0.01）。只有所有进程支持、每个远端代表都提供有效的初始下载测速且速率至多 24 MB/s 时，才比较首步无损压缩的成本。编码不划算、缺少测量、链路更快或首步为空时发送完整状态。首步压缩后，最晚到零基第 8 步发送一份完整权重用于测速。

在 Wi‑Fi 等吞吐会波动的链路上，`weight_wire["remote_samples"]` 可按 `sample_phase` 对应到前一次已完成的下载。对 `sample_s > 0` 的记录，用 `sample_bytes / sample_s` 可计算应用读取已发布权重块的速度，再与各设备的前向、反向耗时和全局训练步墙钟时间对照。每一步仍需完成全组更新与确认，调整样本分配后，同步时间仍可能占整步的大部分。

Store 在接收组时，原生 TCPStore 路径也可测量优化器所在进程把权重发布到 Store 的速度。框架只在应用确认已经表明有测量价值时抽查全量帧，用同连接的有序确认校准，并扣除固定往返开销。初次确认显示发布较慢时，可暂留随后发送的同尺寸确认帧作为前驱。两次确认一致后，压缩预算会同时计入一次根端发布和最慢接收端的下载。`weight_wire["publication"]` 记录根端的采样及用于选路的速率，接收端的原始读块观测继续单独记录。

在 M5 与 RTX 4080 两台主机、两颗 CPU 和两张 GPU 共同训练的 TinyDecoder 上，固定样本分配与算子路径后，无损传输使四个种子的四步训练吞吐提高 10.41%，配对 95% 区间为 [4.06%, 16.99%]。改用普通入口、开启动态分配后，两个新种子的十步训练分别快 18.16% 和慢 8.25%，验证损失逐对相同。合计上传和下载的跨机 Store 消息值均减少约 12.7%。在线训练的稳定提速仍待验证。

`benchmarks/hybrid_decoder_scaling.py` 可在同一个四层 TinyDecoder 上复核强扩展。下面的 Windows 或 Linux 单机示例使用同一份初始权重和 Tiny Shakespeare 样本，比较 RTX 单设备训练与 RTX、CPU 共同训练。Apple Silicon 可将 `cuda` 换成 `mps`。两组报告都包含完整训练步吞吐、留出集损失以及每个进程实际处理的样本区间。

```sh
python benchmarks/train.py prepare --data .training/tiny-shakespeare.txt
python benchmarks/hybrid_decoder_scaling.py --make-fixture --batch 64 --steps 6 --fixture .training/decoder64.pt
python benchmarks/hybrid_decoder_scaling.py --mode native --devices cuda --microbatches 32 --batch 64 --steps 6 --fixture .training/decoder64.pt --output .training/decoder-gpu.json
python benchmarks/hybrid_decoder_scaling.py --mode hybrid --devices cuda,cpu --microbatches 32,8 --batch 64 --steps 6 --fixture .training/decoder64.pt --output .training/decoder-mixed.json
```

使用 `--mode cluster` 可比较每台主机各自训练与所有主机共同训练。先在每台参与主机使用同一份测试文件测量本机的 CPU 和 GPU。在双机测量中，只需主机 0 读取测试文件并保存报告。将示例中的 `HOST0` 替换为两端均可访问的主机 0 地址，每次作业在两端使用相同的新前缀。

```sh
# 单机基线，各主机分别运行
python benchmarks/hybrid_decoder_scaling.py --mode cluster --batch 64 --steps 6 --fixture .training/decoder64.pt --output .training/local64.json
# 双机训练，主机 0
python benchmarks/hybrid_decoder_scaling.py --mode cluster --num-nodes 2 --node-rank 0 --master-addr HOST0 --master-port 29500 --store-prefix decoder64-run1 --batch 64 --steps 6 --fixture .training/decoder64.pt --output .training/cluster64.json
# 双机训练，主机 1
python benchmarks/hybrid_decoder_scaling.py --mode cluster --num-nodes 2 --node-rank 1 --master-addr HOST0 --master-port 29500 --store-prefix decoder64-run1 --batch 64 --steps 6
```

TinyDecoder 的 `cluster` 训练入口自动向启动器请求最多四个 PyTorch 算子内线程，沿用已有的外部线程约束。手动启动的 `hybrid` 入口也会在 Linux CPU 工作进程中按核心数调整默认四线程。允许的核心收紧时减少线程，恢复后可升回原上限。首次读取失败时使用初始线程预算，此后读取失败则沿用最近确认的线程数。其他设备默认使用初始配置。

每台主机可用 `--cpu-threads N` 显式固定线程数，或用 `--cpu-thread-change` 指定变更计划，这两类设置均优先于自动调整。例如，可在其中一台主机的 48 步训练命令中加入 `--cpu-threads 4 --cpu-thread-change 13=8 --cpu-thread-change 25=4 --cpu-thread-change 37=8`。该主机的 CPU worker 在指定步开始前调整线程数，切换耗时计入整段训练。每个 worker 的 `cpu_thread_history` 按「起始步、实测线程数」记录配置。顶层 `cpu_threads_by_rank` 给出训练结束时各 rank 的实测值，`cpu_threads` 为主进程初始配置。验证阶段使用主进程初始线程数。

对比时先核对 `fixture_identity` 和验证损失，再比较 `tokens_per_second`。报告给出各设备实际处理的样本数、计算秒数、每步跨主机梯度与权重的消息值字节数，以及主进程运行每个训练步的墙钟时间。每个远端接收进程分别记录已发布权重块的实际读取时间，含最后一帧。等待块清单的时间可能包含其他设备的计算，单独排除。不同进程的计时可以重叠。整段吞吐覆盖第一步到最后一次同步，初始化与验证单独执行。

同一个 321 万参数 TinyDecoder 在 M5 与 RTX 4080 两台机器上完成了八种设备组合的测试。全局批量 512、序列长度 128、六次 AdamW 更新时，三个种子的整段吞吐中位数分别为 RTX 4080 单卡 541,420 token/s、跨机两张 GPU 合计 6,089 token/s、跨机两张 GPU 加两颗 CPU 合计 5,607 token/s。这些数值包含第一步和最后一次同步，两台机器通过局域网和 SSH 隧道交换 FP32 梯度与权重。

在 Mac M5 和 Windows i7-13700KF／RTX 4080 上，残差 MLP 的首轮 88 次对照覆盖了单设备、同机和跨机训练。隐藏宽度 256、全局批量 2,048 时，单个 M5 CPU 进程和单张 RTX 4080 的吞吐中位数分别为 970,652 和 759,269 样本/s。四设备逐进程通信为 3,388 样本/s。在四个新种子的动态分配对照中，主机内先合并梯度将 64 步耗时中位数从 46.73 秒降至 27.31 秒，跨机模型消息字节约减半。该负载的单机计算仍快于跨机同步训练。

**PyTorch 数据并行。** `forest_p.distributed.distributed_session` 管理进程组。每个 GPU 进程按本地 rank 绑定设备，`session.wrap(model)` 将模型封装为 `DistributedDataParallel`。CUDA 优先采用 NCCL，也可在具备所需通信能力的环境使用 Gloo。分布式训练示例按 rank 切分全局批量，按有效 token 数归并验证损失，并保存模型、优化器、采样器和各进程的随机状态。可选的 DeepSpeed ZeRO-2 对照使用 CUDA、NCCL 和分片检查点。

**Rust 作业执行器。** 仓库另有一套独立的矩阵与向量执行器。它通过 Tokio 异步提交作业，返回可等待的句柄，按任务依赖和可用资源将工作分块派发给 Rayon CPU 线程池或 Metal 后端。集群组件通过 gRPC 在节点间预留资源、分派作业，并通过检查点恢复已完成的分块。Python 模型训练直接使用 PyTorch 的计算图和进程组。

## 用例与性能

训练用例包含 Tiny Shakespeare 字符级因果语言模型，以及同一四分类任务上的线性分类器和残差 MLP。语言模型基准在同一设备上固定模型、初始参数、训练数据和精度，配对比较开启与关闭 forest-p 的完整训练步。稳态吞吐衡量单位时间内处理的有效 token 数。达到指定验证损失的耗时从进程启动开始，包含编译、训练和验证。

安装训练适配层后，在源码根目录运行 `python benchmarks/classification.py` 即可在自动选定的设备上训练两个分类模型。语言模型也可使用默认设备：

```sh
python benchmarks/train.py prepare --data .training/tiny-shakespeare.txt
python benchmarks/train.py smoke --data .training/tiny-shakespeare.txt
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
