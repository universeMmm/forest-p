# Qwen 双端训练前检查

在源码目录安装 `python -m pip install ".[lora]"`。准备本地、未量化的 Qwen2 或 Qwen2.5 基座、分词器和 safetensors 权重。以下命令使用示例训练和验证文本，默认每条最多 32 个 token，全局批量 2，训练预算 2 步。可替换为自己的 `--train`、`--validation` 和训练参数。两端文件路径可以不同。

## 单机先检查

在 Mac 上同时检查 MPS 和 CPU。只有 CPU 时可改用 `--mode single --devices cpu`。每次都给节点 0 一个全新的输出文件名。

```sh
python benchmarks/qwen_cluster.py --preflight --mode local-pair --devices mps cpu --model-dir /path/to/Qwen2.5-0.5B --output checked-local.json
```

一次预检会读取全部权重文件。在两个进程中各读一次，预计磁盘读取量可按权重文件大小的两倍估算，文件系统缓存会影响实际读盘量。常规训练不会额外扫描一遍文件。

## 在同一台机器上演练两条命令

在两个终端依次启动，选择同一个空闲端口和本次专用前缀。两个进程通过 `127.0.0.1` 上的 TCPStore 交换结果。此模式限定为预检，禁止传入外部地址。报告中 `contract.mode` 为 `loopback`，`physical_hosts_checked` 为 `false`。

```sh
python benchmarks/qwen_cluster.py --preflight --mode loopback --node-rank 0 --master-port 29541 --prefix check-01 --devices mps cpu --model-dir /path/to/Qwen2.5-0.5B --seed 53820 --output checked-tcp.json
```

```sh
python benchmarks/qwen_cluster.py --preflight --mode loopback --node-rank 1 --master-port 29541 --prefix check-01 --devices mps cpu --model-dir /path/to/Qwen2.5-0.5B --seed 53820
```

要验证拒绝路径，可重新选择前缀、端口、输出文件名，把节点 1 的 `--seed` 改为 `53821`。双方应以非零状态退出，日志指出 `seed` 不同，节点 0 不发布成功报告。若某端未加入或提前退出，另一端可能等到 `--timeout` 到期。排查时保留双方日志。

## 在两台可信主机上检查

各端安装同一版本的脚本与包，分别先做[单机验收](validate_platform.py)。将下方 `mac-host` 换成两端均可解析、节点 0 可以绑定的主机名或实际 IP。仅使用隔离可信网络，确保双方能连接该端口。主机名的语法检查不会预先查询 DNS，也不提供身份认证。示例中的节点 1 使用 CUDA，设备顺序按节点编号固定。

```sh
python benchmarks/qwen_cluster.py --preflight --mode physical --node-rank 0 --master-addr mac-host --master-port 29542 --prefix pair-01 --devices mps cuda:0 --model-dir /path/to/Qwen2.5-0.5B --output checked-pair.json
```

```sh
python benchmarks/qwen_cluster.py --preflight --mode physical --node-rank 1 --master-addr mac-host --master-port 29542 --prefix pair-01 --devices mps cuda:0 --model-dir /path/to/Qwen2.5-0.5B
```

确认两端都成功退出后，在双方去掉 `--preflight`，更换同一个新前缀，给节点 0 换新输出文件名。保留两台机器各自的单设备对照。按[对照说明](ADAPTIVE_VALIDATION.md#预训练-qwen-微调)用 [compare_qwen_cluster.py](compare_qwen_cluster.py) 核对每步损失与验证质量，再看端到端耗时。

### 通过 SSH 隧道连接两台物理主机

在两端将 `--master-addr mac-host` 替换为 `--ssh-tunnel`，保留 `--mode physical`。两台 Mac 都用 MPS 时，两端均传入 `--devices mps mps`。节点 0 使用 `127.0.0.1`，节点 1 通过反向转发访问同端口。这个选项与 `--master-addr` 互斥，双方必须选择相同的连接方式，且操作系统主机名仍须互异。单机演练沿用 `--mode loopback --preflight`。

此参数不会自行建立 SSH 连接。可使用[双 Mac 执行器](run_qwen_macs.py)和既有可信 SSH 主连接自动建立、检查及撤销转发。指定 `--preflight-only` 可只做预检。[实测与复现说明](QWEN_MACS.md)列出了目录、脚本和两种计时边界。

## 如何解释结果

| 检查 | 通过能说明什么 | 仍需另验 |
| --- | --- | --- |
| 设备注册与通信 | 两侧使用相同启动模式和设备顺序，目标设备可完成小型 FP32 加法归约。物理模式还会核对注册的操作系统主机名且要求互异 | 主机名可重复或更改，不能凭此证明机器身份。实际显存、带宽、梯度同步和长任务稳定性需训练验证 |
| 训练输入 | 模型配置、分词后张量、随机种子、训练参数、Transformers 和 PEFT 版本相符。各端可自行选择微批上限和 CPU 线程数 | 只覆盖本次分词结果，未对所有可能的文本做一致性证明 |
| 权重 | 核对单文件或分片索引、标准稠密 Qwen2 参数形状及完整文件摘要。权重文件名、字节数与内容进入合并摘要。合法的词嵌入共享允许省去输出头 | 同一模型重新分片或重新打包可能被保守拒绝。摘要相同不能证明来源可信、参数值有效或模型可训练 |
| 检查点 | 启用状态、间隔、恢复与缩机选项一致。预检不打开检查点，也不写入该目录 | 实际启动时仍要校验检查点、冻结参数和初始适配器，写入文件系统可用性由单机验收另测 |

常规双端训练在加载模型前交换输入和选项。模型加载遇到缺失、多余或不匹配的权重会中止，随后才会校验加载后的冻结基座与初始适配器。预检不构造模型、不创建优化器、不训练、不导出适配器。预检报告包含输入和权重指纹，按内部实验记录保管。

## dev17 在一台 Apple M5 Mac 上的实测

使用本地 Qwen2.5-0.5B、Transformers 4.57.6、PEFT 0.18.1 和随包的两份短文本。两个独立启动器用 MPS 和 CPU，通过回环 TCPStore 会合，分别配置 2、4 个 CPU 线程。每次更换端口和前缀，同时等待两个进程退出。

| 条件 | 节点 0、1 退出码 | 结果 | 从启动到双方退出（秒） |
| --- | --- | --- | ---: |
| 种子 53820 与 53821 | 1、1 | 双方均指出 `seed`，无成功报告 | 9.853 |
| 检查点间隔 2 与 3 | 1、1 | 双方均指出 `interval`，无成功报告，也未创建检查点目录 | 7.333 |
| 种子同为 53820，检查点均关闭 | 0、0 | 通过，单个文件 988,097,824 字节，290 个张量 | 8.042 |

另以相同模型、文本、种子 53820、学习率 0.0001 和每进程 4 个 CPU 线程运行三次真实微调。每次两步、微批上限 1，Q/V 秩 8，540,672 个可训练参数。训练和验证分别有 53、52 个有效目标。联合路径为同一台机器上的 `local-pair`，使用 FileStore。下表按节点 0 的脚本墙钟计时，含启动、建模、校验、训练、验证与工作进程退出，不含解释器启动、最终发布报告及单独执行的预检。

| 按执行次序 | 墙钟秒数 | 训练秒数 | 验证损失 |
| --- | ---: | ---: | ---: |
| 单 M5 | 9.844 | 0.351 | 3.714461 |
| M5＋CPU | 11.594 | 0.592 | 3.714462 |
| 单 CPU | 9.761 | 0.502 | 3.714400 |

逐步损失和最终验证损失的最大差分别为 0.00006573、0.00006243，均在 0.0002 容差内。如此短的作业主要花时间在训练循环以外。联合耗时比本次最快单设备多 1.83 秒。每条路径只有一次观察，不能推断较长任务的性能，也没有验证物理双机。开发包的 `VALIDATION.json` 中 `qwen_local` 收录了预检和三路对照摘要。
