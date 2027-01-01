# 在运行中的作业里试一次更新

从 Relax 仓库根目录运行。每个作业只选一份配置，[SFT](./sft-operator-updates/benchmark.yaml) 和 [GRPO](./rollout-updates/benchmark.yaml) 分开启动。默认是 `benchmark`，训练结果和检查点可能不正确，选好配置后从头训练。正式训练用 `runtime` 在线调整训练和推理的 [Tier 1 参数](./http-api.md#作业模式)。两种模式均须关闭自动故障恢复和健康检查。

以下两个示例各使用一个独占的八卡节点。请先[安装 Relax](../../docs/zh/guide/installation.md)。本地启动脚本可能调用 [local.sh](../../scripts/entrypoint/local.sh) 停止 Ray 和其他 Python 进程。请使用独占节点或隔离的容器。所有进程和客户端需要能读写同一份作业目录，请限制目录权限，保护访问令牌。训练进程会执行提交的候选代码，务必先审查。

## SFT

按 [OpenSearch-VL 说明](../opensearch_vl/data-preparation.md)准备数据。第一个终端设置路径并启动训练。

```bash
export MODEL_DIR=/path/to/models  # 包含 Qwen3.5-9B/
export DATA_DIR=/path/to/data     # 包含 opensearch_vl/32k/
export SAVE_DIR=/path/to/runs
SFT=examples/hot_tune/sft-operator-updates
bash "$SFT/run-qwen3.5-9b-opensearch-vl.sh" "$SFT/benchmark.yaml"
```

脚本把配置复制到本次作业的目录下。相对路径按这份副本解析。在 Ray 头节点另开一个终端，将 `CONTROL` 设为启动脚本输出的 `HTTP job directory`。以下命令使用同一个[客户端](./sft-operator-updates/update.py)，默认访问 `/actor/sft/`。如果使用其他网关，在子命令前加 `--base-url`。

```bash
SFT=examples/hot_tune/sft-operator-updates
CONTROL=/path/printed/by/launcher/update-control
```

### 调整打包预算

默认每卡 24,576 个 token。下面的请求把预算调到 32,768，等实际训练用到新预算后回退。去掉 `--rollback` 可保留新值。用每个回执里的 `active_revision` 确认变更，避免把切换步计入吞吐。

```bash
PYTHONPATH="$PWD" python3 "$SFT/update.py" "$CONTROL" --rollback packing 32768
```

### 替换交叉熵算子

跳过开头两步，等待至少三个可比较的基线步。若刚调整过打包预算，等预算恢复后再收集基线。控制目录和可信候选目录来自同一份 YAML。下面的损失和梯度范围仅供演示，先根据实际基线调整。

```bash
PYTHONPATH="$PWD" python3 "$SFT/update.py" "$CONTROL" --rollback operator \
  sft.chunked_ce "$SFT/runtime_artifacts/te_ce.py" \
  --inbox "$(dirname "$CONTROL")/artifacts" \
  --loss-bounds 0.25 0.85 --grad-norm-bounds 0.5 12 --warmup 1 --steps 4
```

客户端查询作业的调用点，登记源文件摘要，提交计划并等待实际执行。正常回执依次为 `planned`、`verified`、`rolled_back`。默认只测量性能，传入 `--min-speedup 0.01` 可要求吞吐至少提高 1%。**回退恢复算子绑定，已完成的优化器更新仍然有效。** 若要从同一初态和批次比较，见[同布局重放](./http-api.md#同布局-sft-从初态复验)。

### 替换实例方法

在 [SFT YAML](./sft-operator-updates/benchmark.yaml) 中取消 `operator_roles: [actor]` 的注释，保留可信目录，按固定布局启动。通过 `GET /actor/sft/call-sites` 选择已发现的方法，参考[候选签名和登记流程](./http-api.md#发现并替换模块方法)。替换时保持原方法的参数、张量布局、通信行为和梯度语义。

其他试验沿用同一份 YAML，按需要启用对应项。每次只试一个改动，先看作业实际提供的调用点。

| 试验              | 启动选项和操作                                                                                                                                                                |
| ----------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 融合线性交叉熵    | 开启 `runtime_linear_ce`，使用 `sft.linear_ce` 和 [Quack 候选](./sft-operator-updates/runtime_artifacts/quack_linear_ce.py)，需要兼容的硬件和后端。                           |
| 编译或捕获 SwiGLU | 开启 `runtime_swiglu_levels: [3, 4]`，分别以 `sft.swiglu.l3` 和 `sft.swiglu.l4` 试用 [SwiGLU 候选](./sft-operator-updates/runtime_artifacts/swiglu.py)。                      |
| 原生 BDA 融合     | 开启 `megatron_fusions` 和 `unfused_bda_baseline`，将上述 `operator` 及源文件、候选目录参数换成 `fusion '{"bias_dropout_fusion":true}'`，保留损失、梯度和步数参数。           |
| GDN 跨卡交换      | 在兼容的固定 TP、CP 布局上启用 `runtime_gdn_cp: true` 和 `runtime_ce: false`，用 `megatron.gdn_cp` 和 [GDN 候选](./sft-operator-updates/runtime_artifacts/gdn_cp_direct.py)。 |
| 按需采集          | 按 [HTTP API](./http-api.md#sft-工件性能分析与输入采集) 开启输入采集或性能分析。排除采集步后再比较吞吐。                                                                      |

### 切换并行布局

按 YAML 末尾说明关闭固定布局选项，开启 `parallel_topology`，从固定 HF 权重启动同步 SFT。关闭检查点保存、输入采集和动态 CP。默认每次切换都会停止旧训练组，新组从初始权重开始。要复用训练进程，见[从相同初态比较 Actor 配置](#从相同初态比较-actor-配置)。总卡数固定，DP 随 TP、PP 和 CP 调整。以下示例要求卡数和模型分层能支持 PP2。

```bash
PYTHONPATH="$PWD" python3 "$SFT/update.py" "$CONTROL" layout --candidate '{"tp":1,"pp":2,"cp":1}'
```

### 从相同初态比较 Actor 配置

**启动时启用复验，训练中用 HTTP API 切换配置。** 已启动但未启用复验的作业需要带上配置重新启动一次。仅用于独立性能试验，应用和回退都会丢弃当前训练权重、优化器和调度器状态。

**1. 启动作业。** 将下面的内容保存为 `/path/to/hot.yaml`。使用自己的训练脚本时，给 `relax.entrypoints.train` 加上 `--custom-config-path /path/to/hot.yaml`。如果已有自定义 YAML，将这两项合入同一份文件。

```yaml
hot_tune:
  mode: benchmark
sft_updates:
  directory: update-control
  parallel_topology:
    replay_steps: 3
```

启用 `replay_steps` 后，第一次从 HF 加载的初始权重默认保存在各节点的 `/dev/shm`。如需更换存储位置，在启动前把下表中的配置加到 `replay_steps` 同级。训练期间的 REST 请求只提交训练参数。

| 启动配置                                        | 行为                                                                                               |
| ----------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| 省略 `snapshot_directory`                       | 使用 `/dev/shm`，快照占用主机内存。                                                                |
| `snapshot_directory: /local/nvme/snapshots`     | 使用各节点的本地盘。CPU offload 占用较高时优先选这种方式。                                         |
| `snapshot_directory: /path/to/shared/snapshots` | 指向所有 rank 可见、支持共享可写 mmap 的同一挂载。权重跨节点分片或切换后需要从其他节点读取时使用。 |
| `snapshot_directory: null`                      | 不建快照，切换时替换训练进程并重新加载 HF。                                                        |

将示例路径替换为实际挂载的绝对路径。Relax 在其中创建作业独占的子目录，作业结束时清理。训练进程已退出时，Relax 会尝试在原节点上清理。节点失联或整个作业被强杀后可能需要手动清理残留目录。

多机 SFT 按全局层号区分流水段。能看到同一目录的进程共用一份快照。跨节点的 DP/CP 副本使用本地盘时，每个节点都要保存一份本地完整权重，节点内的副本只写一次。若某个张量在本节点只有部分分片，或切换后需要读取其他节点的层，请使用共享盘。请预留初始权重、优化器及文件缓存所需的空间。注册到 CUDA 的 PLE 文件页在使用期间无法回收。空间不足时请换路径后重新启动。

沿用本页 [SFT](#sft) 的模型、数据和输出路径时，直接把 YAML 作为示例脚本的第一个参数。脚本会复制配置并传入 `--custom-config-path`。`update-control` 相对于训练实际加载的 YAML 所在目录解析。

```bash
bash examples/hot_tune/sft-operator-updates/run-qwen3.5-9b-opensearch-vl.sh /path/to/hot.yaml
```

**2. 在基线训练期间提交候选。** 在 Ray 头节点另开终端，把 `CONTROL` 换成启动日志里的 `HTTP job directory`。以下命令将 TP2 切到 TP1。`update.py` 是 [HTTP 客户端](./http-api.md#改配置并重启角色)，负责提交计划、申请执行并等待首次有效参数更新。接入自己的调优程序时可以直接调用 API。

```bash
CONTROL=/path/printed/by/launcher/update-control
PYTHONPATH="$PWD" python3 examples/hot_tune/sft-operator-updates/update.py \
  "$CONTROL" layout --candidate '{"tp":1}'
```

`replay_steps: 3` 表示每三步回到数据集起点，在窗口之间处理切换请求。没有请求时只回卷数据，模型继续训练。每个窗口都会重新预处理数据，随机增强可能产生差异。

从第 0 步启动同步 Megatron BF16 DDP，关闭检查点保存、输入采集、动态 CP、异步预打包、`resident_reset`、FP8 参数存储和备用 worker。使用快照时，后续在原进程中按新布局读取分片。若启用 `prestart_workers`，省略快照路径会沿用备用进程从 HF 加载的方式。

## GRPO

按 [DAPO Math 快速开始](../../docs/zh/guide/quick-start.md)准备模型和数据。[GRPO YAML](./rollout-updates/benchmark.yaml) 默认演示全异步训练时调整 Rollout TP。要在正式训练中调并发，先把 `hot_tune.mode` 改为 `runtime`，保持算子和诊断选项关闭。作业启动后不能切换模式。

```bash
export MODEL_DIR=/path/to/models  # 包含 Qwen3-4B/
export DATA_DIR=/path/to/data     # 包含 dapo-math-17k/dapo-math-17k.jsonl
export SAVE_DIR=/path/to/runs
export EXP_NAME="qwen3-4b-rollout-$(date +%Y%m%d-%H%M%S)"
bash examples/hot_tune/rollout-updates/scripts/run-qwen3-4B-8xgpu.sh
```

在 Ray 头节点另开一个终端，设置 `CONTROL` 为启动脚本输出的 `Rollout update directory`。按模式选择一条命令。客户端默认访问 `/rollout/`，其他网关用 `--url` 指定。

```bash
CONTROL=/path/printed/by/launcher/update-control/rollout
CLIENT=examples/hot_tune/rollout-updates/update.py

# runtime 或 benchmark。每个副本的并发从 8 调至 4，再恢复。
PYTHONPATH="$PWD" python3 "$CLIENT" "$CONTROL" --concurrency 4 --rollback

# 仅 benchmark。四个 TP1 副本切为两个 TP2 副本，再恢复。
PYTHONPATH="$PWD" python3 "$CLIENT" "$CONTROL" --tp 2 --rollback
```

TP 切换会排空请求、分批替换副本、同步权重并检查生成结果。核对 `applied` 和 `rolled_back` 回执中的 `layout`、`active_revision` 和 `elapsed_seconds`。并发变更按计划回执的 `boundary` 在推权准备或下一批生成前生效。若收到 HTTP 409 和 `RUNTIME_GUARANTEE_UNAVAILABLE`，请求未入队。

### 只重建训练 Actor

在从 HF 初态启动的 Megatron BF16 DDP hybrid 或 colocated 作业中，使用以下配置并通过 [Actor 的角色重配置接口](./http-api.md#改配置并重启角色)提交候选。为作业选择独占的控制目录和维护标识，快照存放在控制目录下。多机存储要求与 SFT 相同。

```yaml
hot_tune:
  mode: benchmark
  directory: /path/to/job-control
  maintenance_id: grpo-replay
  actor_replay: true
```

应用和回退都会丢弃训练进度。Rollout 保留进程，暂停采样并重置数据源，收到新权重后重新采样。自定义数据源需实现 `rewind_for_actor_replay`。同一批提示可能生成不同的回答。需要从 checkpoint 续训时保持 `actor_replay` 关闭。

开启 `actor_replay` 后，Actor 只接受重配置及其回退，不能手动停止或启动。如果旧训练状态已释放而原地重建失败，需要重启作业。此时不要等待 `recovered`。

从同一个训练步边界计时，`seconds.boundary_to_ready` 表示所有训练 rank 就绪，`boundary_to_resume` 表示允许继续采样。再次查询执行回执，等到 `boundary_to_update` 出现后再记录首次成功更新。

[能力矩阵](./README.md) · [HTTP API](./http-api.md)
