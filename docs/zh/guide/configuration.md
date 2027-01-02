# 配置参考手册

参数分为三类：

1. megatron 参数：Relax 会读取 PYTHONPATH 中的 megatron 里设置的所有参数，可以通过传入如 --tensor-model-parallel-size 2 的方式配置 megatron；
2. sglang 参数：支持环境中安装的 sglang 的所有参数，这些参数需要以 --sglang 起始，例如 --mem-fraction-static 需要通过 --sglang-mem-fraction-static 传入。
3. Relax 自身的参数请见：relax/utils/arguments.py

常见配置用法和示例请参见[快速开始指南](./quick-start.md)。

---

## 集群与资源配置

### Ray 启动参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--rollout-num-gpus-per-engine` | int | 1 | 每个 SGLang 推理引擎使用的 GPU 数，等同于 SGLang 的 tp_size |
| `--num-gpus-per-node` | int | 8 | 每个节点的 GPU 数。如果在 colocate 模式下每个节点使用少于 8 张 GPU 需要设置此值 |
| `--resource` | json | - | Ray 资源配置，JSON 格式。`'{"actor":[副本数, 卡数], "rollout":[副本数, 卡数]}'` |
| `--colocate` | flag | False | 是否将推理引擎和训练 Actor 共置在相同的 GPU 上。开启后会同时将 `--offload` 设为 True |
| `--offload` | flag | False | 等同于同时设置 `--offload-train` 和 `--offload-rollout` |
| `--offload-train` | flag | None | 训练期间是否将训练 Actor 卸载到 CPU。`--colocate` 时始终为 True |
| `--offload-rollout` | flag | None | 训练期间是否将 Rollout 生成器卸载到 CPU。`--colocate` 时始终为 True |
| `--distributed-backend` | str | nccl | 分布式后端 |
| `--distributed-timeout-minutes` | int | 10 | 分布式超时时间（分钟） |

### TransferQueue 数据队列

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--num-data-storage-units` | int | 1 | TransferQueue SimpleStorageUnit Actor 数量 |
| `--per-rank-fetch`（RL 兼容选项；SFT 自动选择） | flag | RL: False / Megatron SFT: True | 让每个 TP/PP rank 都并行地各自从 TransferQueue 拉一份数据，省掉 rank-0 pickle + TP/PP broadcast。跨 rank 一致性依赖 TQ sampler 的 `(partition_id, task_name, dp_rank, batch_index)` 缓存（PP/TP 不变量）。当 `rollout_routed_experts` 出现在 `data_fields` 时自动禁用（jagged NestedTensor broadcast 路径不兼容）。多卡训练推荐配合 `--num-data-storage-units >= TP world size` 使用。在 pickle 主导 `tgd_bcast_tp_time` 时有收益。 |
| `--max-staleness` | int | 0 | TransferQueue 数据系统的最大陈旧度（0=on-policy） |
| `--num-iters-per-train-update` | int | 1 | 全异步流水线中每个 global batch 的迭代次数 |

---

## 训练后端与模式

| 参数 | 类型 | 默认值 | 可选值 | 说明 |
|------|------|--------|--------|------|
| `--train-backend` | str | megatron | `megatron`, `fsdp`, `fsdp_turbo` | 训练后端选择 |
| `--turbo-config` | str | None | YAML 路径或内联 JSON | FSDPTurbo 后端配置 |
| `--qkv-format` | str | thd | `thd`, `bshd` | Megatron 后端的 QKV 布局。`bshd` 模式下不支持动态批处理，必须指定 `--micro-batch-size` |
| `--megatron-to-hf-mode` | str | raw | `raw`, `bridge` | Megatron 到 HF 权重转换方式。`bridge` 使用 megatron bridge 自动转换 |
| `--true-on-policy-mode` | flag | False | - | 是否启用真正的 on-policy 模式 |
| `--fully-async` | flag | False | - | 是否使用全异步训练流水线 |

### FSDPTurbo 配置与支持范围

使用 `--train-backend fsdp_turbo --turbo-config <配置文件> --colocate` 选择该后端。当前支持离线 SFT 和同步 colocate 文本 GRPO；不支持 fully-async、hybrid、critic/reference 模型及独立 log-prob 服务入口，`--kl-coef` 必须为 `0`。

Turbo 仅接受 `sft` 和 `policy_loss`。GRPO 要求 SGLang DP=1、attention-DP=1、PP=1，包括 engine group 的覆盖配置。每个 rollout 的全局样本数不能超过 `--global-batch-size`。

SFT 使用可训练视觉塔时，各 rank 每个 microbatch 必须进入相同的图像/视频分支。

优化器和学习率以 Turbo YAML/JSON 的 `optimizer` 为准，Megatron CLI 优化器参数不会覆盖它。显式 `warmup_steps`（包括 `0`）优先于 `warmup_ratio`。batch size 和数据路径仍通过 CLI 设置。

以下 `relax_performance` 选项控制 Qwen4 Exp 注意力和门控残差。AscendC QHC 和分组 QSA 依赖 910C 统一镜像提供的训练算子。

| 选项 | 默认值 | 其他可选值 |
| --- | --- | --- |
| `qhc_implementation` | `native` | `triton`、`ascendc` 均包含分组 RMSNorm，需保持 `grouped_rmsnorm_implementation` 为 `native`。 |
| `qsa_indexer_implementation` | `triton` | `ascendc` 选择 LightningIndexer。 |
| `qsa_id2mask_implementation` | `eager` | `triton` 要求使用 AscendC 索引器。分组 QSA 直接使用块编号。 |
| `attention_implementation` | `native` | `npu`、`ascendc_grouped`。分组 QSA 要求 TP=1、每次前向一行输入（单篇文档或一个文档包）、使用 AscendC 索引器并设置 `skip_flash_attn_recompute: false`。上下文并行仅支持 Ulysses。训练需要梯度时，前向算子会为反向保存 FP32 输出，因此 Q/K/V 必须为 BF16。 |

对于任意序列长度，分组 QSA 的 `token_budget` 必须是 4 的正整数倍且不超过 2048。每个 rank 上，每个 KV 头最多对应 16 个 Q 头。

未装包时，分组 QSA 仅支持单条无填充的因果序列，即使关闭前缀校验也会检查掩码。CP1 要求形状为 [1, 1, S, S] 的完整因果掩码。Ulysses 要求 cp_sequence_length 范围内的所有 token 有效，只裁掉 CP 对齐产生的尾部填充。

Qwen4 Exp SFT 支持同时启用 MTP 和分块损失。GRPO 在 CP=1 时支持分块损失，开启 `relax_performance.use_packing: true` 后还支持 Ulysses CP 和 MTP。设置 TP=1、`memory.chunk_loss: true`、`memory.chunk_batch: false`，并将 `memory.chunk_loss_size` 设为正整数。

本地 SFT 装包要求 MBS=1、正数 token 预算和逐 token loss。长度分轮允许每个微批包含多个包。每篇文档保留独立的注意力和监督边界。

`sft_length_sorted_rounds` 开启同步长度分轮，装包时可同时用 `sft_greedy_packing` 启用全局贪心分配。Qwen4 Exp RL 在具备 chunk loss 时，可通过 `use_packing` 启用按身份窗口生成的全局装包计划。响应 log-prob 按各自的文档边界计算。非 1.0 的 rollout temperature 依赖支持温度参数的 Turbo chunk-loss head。

装包 GRPO 每个逻辑样本对应一行文本，每个 rollout 对应一个全局优化器批次。Ulysses CP 大于 1 时，SFT 和 GRPO 取 `max_tokens_per_gpu` 与本批次内最长文档经 CP 补齐后的长度两者中的较小值作为单包容量，控制装包后的序列长度不超过单文档峰值。因此，即使 token 预算较大，长度相近的文档也可能全部单独执行。

SFT 和 GRPO 的单文档微批默认使用原生 chunk loss 前向。GRPO 在采集熵或回放路由的前向中，即使只有一篇文档也走装包路径。路由回放要求 `ulysses_parallel_size: 1`。含 PLE 的模型装包时需使用复制的词表，移除 `vp_plan` 并将 `vocab_parallel_size` 设为 1。多文档微批将 `gdn_implementation` 和 `causal_conv1d_implementation` 同时设为 `ascendc`，并设置 `skip_gdn_recompute: false` 后，GDN 按文档边界执行分段扫描。启用 `attention_implementation: ascendc_grouped`、`qsa_indexer_implementation: ascendc` 和 `skip_flash_attn_recompute: false` 可按文档边界批量执行 QSA。其他后端继续逐文档计算。使用配套的 Turbo chunk loss 输出头时，装包训练支持 MTP。

全层 128-NPU SFT 脚本为 `scripts/training/sft/run-qwen3.8-flash-next-sft-fsdp-turbo-128xnpu.sh`，使用 `configs/turbo_config/qwen3_8_flash_next.yaml`。通过 `HF_CHECKPOINT` 指定模型目录、`DATA_DIR` 指定训练 parquet 所在目录；`LOAD_PATH` 用于续训，`SAVE_INTERVAL` 可覆盖默认的 5000 步保存间隔。始终开启 per-token loss。

八机配方需在各节点设置 `MASTER_ADDR` 为头节点名称、`POD_NAME` 为本节点名称、`HOST_IP` 为本节点通信 IP。

在仓库根目录构建 Megatron 和 FSDPTurbo 共用的镜像。

```bash
docker build -f docker/Dockerfile.npu -t relax-npu:cann92 .
```

使用 `docker/Dockerfile.npu` 构建镜像，启动时通过 `--train-backend fsdp_turbo` 和 `--turbo-config` 选择 FSDPTurbo。

通过 `--load` 恢复 DCP 或 legacy checkpoint 均需 `lr_scheduler.pt`，缺少该文件的旧 checkpoint 会报错。新训练使用兼容的 HF 模型目录作为 `--hf-checkpoint`，不能直接使用 DCP 目录。

Turbo checkpoint 恢复模型、步数、优化器（未跳过时）和 scheduler 状态；目前不保存或恢复 Python、NumPy、PyTorch CPU 或加速器的 RNG 状态，`--no-save-rng`、`--no-load-rng` 在 Turbo 后端无效。因此，包含 dropout 等随机操作的训练不保证与连续运行精确一致。

checkpoint 写入失败可重试，已完成的步目录禁止覆盖。PLE 的 HF 初始化要求索引中包含 `ngram_embedding.shard_*` 权重，不支持整表和 VP sidecar 导出。

启用 Turbo 模型保存时，driver 和全部训练 rank 必须将 `--save` 挂载为同一可读写共享目录，支持跨客户端 `flock`、原子重命名和发布后的可见性；拒绝 NFS 的 `nocto`、`nolock` 和 `local_lock=all/flock`。启动时会核对发布代次，未启用保存时不创建发布锁。发布锁等待 30 秒后报错；进程退出时锁自动释放。

driver 与训练 rank 使用不同 UID 时，应在启动前预置共享组可写（如 `0660`）的 `.checkpoint-publication.lock`，或配置相应的默认 ACL；仅保存目录可组写不足以保证锁文件可写打开。

---

## 检查点配置

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--hf-checkpoint` | str | None | Hugging Face 模型路径，用于提供 tokenizer、模型配置和初始化 SGLang。DPO 未设置 `--ref-load` 时，也会从此处加载冻结参考模型的权重。 |
| `--ref-load` | str | None | 参考模型检查点路径；未设置 `--load` 时，也用于初始化训练。DPO 支持本地 Hugging Face 或原生 Megatron 检查点；省略此参数时使用 `--hf-checkpoint`。 |
| `--ref-ckpt-step` | int | None | 从原生 Megatron 参考检查点加载的步数。默认使用检查点记录的迭代。 |
| `--load` | str | None | 用于初始化或恢复训练的 Actor 检查点。DPO 续训时指向已保存的 DPO 检查点；从原生 SFT 检查点开始新训练时需同时设置 `--finetune`。 |
| `--save` | str | None | 训练中模型的保存路径 |
| `--save-interval` | int | None | 模型保存间隔（步数） |
| `--save-hf` | str | None | Megatron 后端时保存 HuggingFace 格式模型的路径。路径可包含 `{rollout_id}` 占位符 |
| `--async-save` | flag | False | 异步保存检查点 |
| `--no-save-optim` | flag | False | 保存检查点时不保存优化器状态。减少检查点大小但无法从该检查点恢复训练 |
| `--rotate-ckpt` | flag | False | 是否轮换检查点。需要同时设置 `--save`、`--save-interval` 和 `--async-save` |
| `--max-actor-ckpt-to-keep` | int | None | 保留的最大 Actor 检查点数 |
| `--checkpoint-engine-backend` | str | nccl | 检查点引擎后端 |
| `--critic-load` | str | None | Critic 模型检查点路径。None 时等于 `--load` |
| `--critic-save` | str | None | Critic 模型保存路径 |

选中原生 Megatron 检查点后，缺失对应 iteration 目录会直接报错，不再回退到 HF 初始化。加载 DCP 前会检查分片文件是否缺失或被截断。续训需要优化器、scheduler 和 RNG 状态；有意重置时，使用 `--no-load-optim` 重置优化器与 scheduler、`--no-load-rng` 重置 RNG，或使用 `--finetune` 从原生模型权重开始新训练。这些选项不会修复损坏的分片。Megatron release 检查点仍按仅加载权重处理。从 HF 权重初始化时，请明确指定 HF 来源。

原生续训仅支持当前训练运行时保存的检查点，要求 Megatron Core 和 Bridge 版本一致，且模型、检查点和优化器配置兼容。如果要保留旧检查点的训练状态，请使用保存它时的 Relax 代码版本和训练镜像续训。

如果要在新版中接着训练这些权重，请先在原运行时[导出标准 Hugging Face 权重](./model-conversion.md)。启动新版训练时，将 `--hf-checkpoint` 和 `--load` 都指向导出的 HF 目录，并指定新的 `--save` 目录。新训练从第 0 步开始，重新初始化优化器、scheduler、随机数状态和数据进度。

---

## 数据配置

### 数据集

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--prompt-data` | str | None | 训练 Prompt 数据集路径 |
| `--input-key` | str | input | 数据集中输入字段的 key |
| `--label-key` | str | None | 数据集中标签字段的 key |
| `--conversation-key-map` | json | None | 将非 OpenAI 格式的对话消息改写成 SFT 期望的 `{role, content}` 结构的 JSON 映射。一个扁平 map 同时覆盖两种重命名：**字段名重命名**（作用于每个消息 dict 的所有 key，例如 `from`→`role`、`value`→`content`）与 **role 值重命名**（仅作用于重命名后名为 `role` 字段的值，例如 `human`→`user`、`gpt`→`assistant`——因此消息正文中即使出现相同词也不会被误改）。仅在未设置 `--label-key`（即 `--input-key` 整列为完整的 messages list）时生效。sharegpt 示例：`'{"from":"role","value":"content","human":"user","gpt":"assistant"}'` |
| `--metadata-key` | str | metadata | 数据集中元数据字段的 key |
| `--tool-key` | str | tools | 应用 Chat Template 时的 tools 字段 key |
| `--apply-chat-template` | flag | False | 将输入作为 OpenAI message 格式应用 Chat Template |
| `--apply-chat-template-kwargs` | json | {} | Chat Template 的额外参数 |
| `--system-prompt` | str | None | 可选的系统提示词，会添加到用户输入之前。最终消息为 `<system_prompt> + <dataset_prompt>` |
| `--rollout-shuffle` | flag | False | Rollout 时是否打乱 Prompt 顺序 |
| `--rollout-seed` | int | 42 | Rollout 的随机种子，用于打乱 Prompt 和随机采样 |
| `--use-streaming-dataset` | flag | False | 使用流式数据集以节省内存 |
| `--streaming-buffer-size` | int | 10000 | 流式数据集的缓冲区大小 |
| `--prefetch-chunk-size` | int | 32 | 每轮预取时分派到线程池的样本数。较大的值可以提高吞吐量但也会增加内存压力。仅在设置了 `--use-streaming-dataset` 且数据集包含多模态数据时生效 |
| `--prefetch-max-cached` | int | 256 | 预取缓存中保留的最大预加载样本数。缓存满时后台预取线程会暂停，直到消费者释放空间。设为 0 可禁用预取。仅在设置了 `--use-streaming-dataset` 且数据集包含多模态数据时生效 |
| `--prefetch-num-workers` | int | 1 | 预取缓冲区中用于 I/O 密集型媒体解码（视频/图像）的并行工作线程数。设为 1 可序列化所有解码操作（对 FFmpeg 非线程安全问题最安全）。较高值可提高并行度，但在某些平台上可能触发 EAGAIN 错误。仅在启用预取时生效 |
| `--custom-prompt-path` | str | None | 自定义 Prompt 转换函数的 Python 点分导入路径。该函数在对话/多模态处理之前调用。函数签名：`def custom_fn(prompt, data: dict) -> prompt`。示例：`my_package.prompt_utils.add_prefix` |
| `--data-source-path` | str | `relax.engine.rollout.data_source.RolloutDataSourceWithBuffer` | Rollout 数据源类路径 |
| `--start-rollout-id` | int | None | 起始 Rollout 步数。未设置时会尝试从 `--load` 的检查点中读取 |

### 多模态数据

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--multimodal-keys` | json | None | 多模态数据字段映射。示例：`'{"image": "image_key"}'` |
| `--use-audio-in-video` | flag | False | 是否处理视频中的音频 |
| `--image-max-token-num` | int | None | 图像处理的最大 Token 数。未设置时使用默认值 16384 |
| `--image-min-token-num` | int | None | 图像处理的最小 Token 数。未设置时使用默认值 4 |
| `--video-min-token-num` | int | None | 视频帧处理的最小 Token 数。未设置时使用默认值 128 |
| `--video-max-token-num` | int | None | 视频帧处理的最大 Token 数。未设置时使用默认值 768 |
| `--video-fps` | float | None | 视频处理的目标 FPS。未设置时使用默认值 2.0 |
| `--video-fps-min-frames` | int | None | 视频处理的最少帧数。未设置时使用默认值 4 |
| `--video-fps-max-frames` | int | None | 视频处理的最多帧数。未设置时使用默认值 768 |
| `--image-resize-scale-factor` | int | None | 图像缩放尺寸对齐因子。默认使用 `patch_size * spatial_merge_size`（通常为 28）。设为 0 可禁用对齐 |
| `--audio-sample-rate` | int | None | 音频处理的采样率。未设置时使用默认值 16000 |
| `--frame-factor` | int | None | 帧数对齐因子。未设置时使用默认值 2 |
| `--mm-processor-pool-size` | int | 0 | 多模态处理器池大小。0（默认）禁用进程池，使用 ThreadPoolExecutor。设置为正整数时，创建指定数量 worker 的 ProcessPoolExecutor，实现无 GIL 竞争的真正并行 |

---

## Rollout 配置

### 采样参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--num-rollout` | int | None | 总 Rollout 轮数。与 `--num-epoch` 二选一 |
| `--num-epoch` | int | None | 训练 Epoch 数。会根据数据集大小自动计算 `num_rollout`。若同时设置 `--num-rollout` 则此参数被忽略 |
| `--rollout-batch-size` | int | **必填** | 每轮采样的 Prompt 数量。总数据量 = `rollout-batch-size * n-samples-per-prompt` |
| `--n-samples-per-prompt` | int | 1 | 每个 Prompt 生成的响应数量 |
| `--rollout-temperature` | float | 1.0 | 推理引擎的采样温度 |
| `--rollout-top-p` | float | 1.0 | 推理引擎的 Top-p 采样参数 |
| `--rollout-top-k` | int | -1 | 推理引擎的 Top-k 采样参数。-1 表示不使用 |
| `--rollout-max-response-len` | int | None | 响应的最大长度，等同于 SGLang 的 `max_tokens` |
| `--rollout-max-prompt-len` | int | None | Prompt 的最大长度。设置后会在数据集初始化时过滤长 Prompt |
| `--rollout-max-context-len` | int | None | 推理引擎的最大上下文长度。不应超过 HuggingFace 模型 `config.json` 中的 `max_position_embeddings` |
| `--rollout-stop` | str (列表) | None | Rollout 时的停止词。可以是一个或多个字符串 |
| `--rollout-stop-token-ids` | int (列表) | None | Rollout 时的停止 Token ID |
| `--rollout-skip-special-tokens` | flag | False | 响应中是否跳过特殊 Token |

### 过采样与动态过滤

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--over-sampling-batch-size` | int | None | 采样批次粒度。None 时使用 `rollout-batch-size` 的值。必须 >= `rollout-batch-size` |
| `--dynamic-sampling-filter-path` | str | None | 动态采样过滤函数路径。用于实现类似 DAPO 的过滤（如排除全部正确或全部错误的样本）。示例：`relax.engine.filters.dynamic_sampling_filters.check_reward_nonzero_std` |
| `--buffer-filter-path` | str | None | Buffer 过滤函数路径。函数签名：`list[list[Sample]]` -> `list[list[Sample]]` |

### Partial Rollout

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--partial-rollout` | flag | False | 启用部分 Rollout。未完成的样本会被回收到数据缓冲区，适合长响应场景 |
| `--partial-rollout-max-aborted-count` | int | None | 样本被中断的最大次数。达到阈值后不再中断该样本，保证其完成生成 |
| `--mask-offpolicy-in-partial-rollout` | flag | False | 部分 Rollout 中是否 mask 之前的生成内容。设置后只有 on-policy 生成的 Token 参与训练 |

### 权重更新

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--update-weight-buffer-size` | int | 512MB | 权重更新的缓冲区大小（字节）。分块更新权重，对 MoE 模型有用 |
| `--update-weights-interval` | int | 1 | 权重更新间隔 |
| `--keep-old-actor` | flag | False | 是否在训练过程中保留 Rollout 模型 |
| `--use-shard-p2p-weight-sync` | flag | False | 开启 CUDA Megatron Shard P2P 权重同步（支持 Colocate 与 Fully Async / Hybrid，不满足准入条件时自动回退原生路径）。详见 [Shard P2P 权重同步](./shard-p2p-weight-sync.md) |
| `--shard-p2p-staging-buffer-size` | int | 128 | Shard P2P 固定双缓冲单槽大小（MiB）；紧显存场景可调小至 `64` 或 `32` |
| `--check-shard-p2p-weight-consistency` | flag | False | Shard P2P 首轮同步（`v=1`）与原生 Bridge 做全量 64 位逐位校验 |

### 外部推理引擎

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--rollout-external` | flag | False | 使用外部 SGLang 实例而非框架内启动的实例 |
| `--rollout-external-engine-addrs` | str (列表) | None | 外部引擎的地址和端口列表 |

### SGLang 引擎参数

更多参数请参照 SGLang 官方文档。

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--sglang-mem-fraction-static` | float | - | SGLang 静态内存分配比例 |
| `--sglang-profile` | flag | False | 启用 SGLang 引擎的 torch profiling。在 Rollout 推理期间触发，每步保存 profile trace |
| `--sglang-profile-steps` | int (列表) | None | 指定要进行 SGLang profiling 的绝对 rollout step ID（0-indexed）列表。优先级高于 `--sglang-profile-step-start/end`。例如 `--sglang-profile-steps 3 10 50` |
| `--sglang-profile-step-start` | int | None | SGLang profiling 的起始 rollout step（**inclusive**，0-indexed）。与 `--sglang-profile-step-end` 配合指定连续范围。设置了 `--sglang-profile-steps` 时被忽略 |
| `--sglang-profile-step-end` | int | None | SGLang profiling 的结束 rollout step（**inclusive**，0-indexed）。与 `--sglang-profile-step-start` 配合指定连续范围。设置了 `--sglang-profile-steps` 时被忽略。例如 start=2, end=4 会采集 step 2, 3, 4 |
| `--sglang-profile-output-dir` | str | None | SGLang profile trace 的输出目录。默认使用 `traces/<tb_experiment_name>/sglang_trace` |
| `--sglang-profile-num-steps` | int | 3 | 每轮 Rollout 中要 profile 的 SGLang 前向步数。-1 表示 profile 整个 Rollout 步，直到调用 `stop_profile` |
| `--sglang-profile-activities` | str (列表) | ["CPU", "GPU"] | 要 profile 的活动类型（例如 `CPU GPU`） |
| `--sglang-profile-by-stage` | flag | False | 按阶段（prefill/decode）分别进行 profile |
| `--sglang-profile-with-stack` | flag | False | 在 profile trace 中记录调用栈 |
| `--sglang-profile-record-shapes` | flag | False | 在 profile trace 中记录张量形状 |

### 自定义 Rollout 函数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--rollout-function-path` | str | `relax.engine.rollout.sglang_rollout.generate_rollout` | Rollout 生成函数路径 |
| `--custom-generate-function-path` | str | None | 自定义 generate 函数，替换默认 rollout 中的 generate 函数。适合实现多轮对话、function calling 等特殊逻辑 |
| `--rollout-data-postprocess-path` | str | None | Rollout 数据后处理函数，在获取完所有数据（包含 log_probs）后调用。可用于更新 loss mask |
| `--custom-rollout-log-function-path` | str | None | 自定义 Rollout 日志函数 |
| `--custom-eval-rollout-log-function-path` | str | None | 自定义评估 Rollout 日志函数 |

---

## 批处理配置

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--global-batch-size` | int | None | 全局批次大小。定义执行一次参数更新（optimizer.step）所需的样本量 |
| `--micro-batch-size` | int | 1 | 微批次大小。开启 `--use-dynamic-batch-size` 后该值被忽略 |
| `--num-steps-per-rollout` | int | None | 每次 Rollout 的训练步数。等效于设置 GBS = `rollout_batch_size * n_samples_per_prompt / num_steps_per_rollout` |
| `--use-dynamic-batch-size` | flag | False | 启用动态批处理。根据样本长度动态打包，使每个 micro-batch 的总 Token 数接近 `--max-tokens-per-gpu` 限制 |
| `--max-tokens-per-gpu` | int | None | 每个 GPU 的最大 Token 数。启用动态批处理时必须设置。使用 CP 时应设为约 `max_response_len / cp_size` |
| `--log-probs-max-tokens-per-gpu` | int | None | 计算 log probs 时每个 GPU 的最大 Token 数。None 时等于 `max-tokens-per-gpu` |
| `--balance-data` | flag | False | 在静态/序列长度均衡路径上使用 `karmarkar_karp` 在数据并行 rank 间平衡 Token 数量。全异步结合 `--use-dynamic-batch-size` 时，动态 batch 路径会通过 `StreamingTokenBudgetSampler` 自动做 DP token 均衡；该 flag 可传入但不会额外改变行为。注意同一 Prompt 的不同响应可能被分到不同训练步 |

---

## 并行配置

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--tensor-model-parallel-size` | int | 1 | 张量并行大小 |
| `--pipeline-model-parallel-size` | int | 1 | 流水线并行大小 |
| `--sequence-parallel` | flag | False | 启用序列并行 |
| `--context-parallel-size` | int | 1 | 上下文并行大小 |
| `--expert-model-parallel-size` | int | 1 | 专家并行大小（MoE 模型） |
| `--expert-tensor-parallel-size` | int | 1 | 专家张量并行大小 |

### 重计算

重计算部分使用的是 Megatron 原生参数，具体可参考 Megatron 文档。

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--recompute-granularity` | str | - | 重计算粒度：`full`、`selective` |
| `--recompute-method` | str | - | 重计算方法：`uniform`、`block` |
| `--recompute-num-layers` | int | - | 重计算层数 |

---

## 优化器配置

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--lr` | float | 1e-6 | 学习率 |
| `--optimizer` | str | - | 优化器类型（Megatron 原生参数） |
| `--lr-decay-style` | str | - | 学习率衰减方式（Megatron 原生参数） |
| `--weight-decay` | float | - | 权重衰减（Megatron 原生参数） |
| `--adam-beta1` | float | - | Adam beta1（Megatron 原生参数） |
| `--adam-beta2` | float | - | Adam beta2（Megatron 原生参数） |
| `--clip-grad` | float | 1.0 | 梯度裁剪 |
| `--seed` | int | 1234 | 随机种子 |
| `--optimizer-cpu-offload` | flag | - | 启用 CPU offload 优化器状态（Megatron 原生参数） |
| `--overlap-cpu-optimizer-d2h-h2d` | flag | - | 重叠 CPU 优化器 D2H/H2D 通信（Megatron 原生参数） |
| `--use-precision-aware-optimizer` | flag | - | 使用精度感知优化器（Megatron 原生参数） |
| `--use-distributed-optimizer` | flag | - | ZeRO-1 风格分片优化器状态（Megatron 原生参数） |
| `--overlap-grad-reduce` | flag | - | 反向计算与 grad reduce-scatter 重叠（Megatron 原生参数） |
| `--overlap-param-gather` | flag | - | reduce-scatter 与下一步 param all-gather 重叠，强制配合 `--overlap-grad-reduce`（Megatron 原生参数） |
| `--calculate-per-token-loss` | flag | False | 按 Token 计算损失（Megatron 原生参数） |

### FP16 优化器兼容默认值

| 参数 | FP16 兼容 fallback | 非 FP16 的 Megatron 原生默认值 | 说明 |
|------|--------------------|--------------------------------|------|
| `--initial-loss-scale` | `32768` | `2**32` | 动态 loss scaling 的初始 scale |
| `--min-loss-scale` | `1` | `1` | 动态 loss scaling 的最小 scale |
| `--use-precision-aware-optimizer` / `--no-use-precision-aware-optimizer` | 开启 | 关闭 | 开启或关闭 TransformerEngine 精度感知优化器 |
| `--store-param-remainders` / `--no-store-param-remainders` | 关闭 | 开启 | 控制分布式优化器是否保存参数余数 |

使用动态 FP16 loss scaling（未设置 `--loss-scale`）时，Relax 会为缺省选项保留历史兼容值，并用一条 warning 列出实际采用的 fallback。设置静态 `--loss-scale` 后，`--initial-loss-scale` 和 `--min-loss-scale` 不再生效，因此 Relax 不会为它们补默认值、执行校验或发出 warning；两个布尔优化器选项缺省时仍使用 FP16 兼容值。显式传入当前生效的选项即可消除 warning。动态模式下，两个 scale 必须为大于零的有限值，且 `--min-loss-scale` 不能大于 `--initial-loss-scale`。非 FP16 默认值直接取自 Megatron 的 `OptimizerConfig`。

Qwen3-4B FP16 脚本会显式配置全部四项。传给脚本的额外参数会追加到训练命令末尾，因此可以覆盖脚本值而无需修改文件：

```bash
bash scripts/training/text/run-qwen3-4B-fp16-8xgpu.sh \
  --initial-loss-scale 65536 \
  --min-loss-scale 2 \
  --no-use-precision-aware-optimizer \
  --store-param-remainders
```

### 优化器 Flag 兼容性

| 场景 | `--use-distributed-optimizer` | `--overlap-grad-reduce` / `--overlap-param-gather` |
|---|---|---|
| 纯文本 Dense | ✅ | ✅ |
| Dense VL，CP = 1 | ✅ | ✅ |
| Dense VL，CP > 1 | ✅ | ❌ |
| MoE | ✅ | ❌ |

---

## 算法配置

### 优势估计

| 参数 | 类型 | 默认值 | 可选值 | 说明 |
|------|------|--------|--------|------|
| `--advantage-estimator` | str | grpo | `grpo`、`score_centering`、`gspo`、`sapo`、`cispo`、`m2po`、`fipo`、`rloo`、`ppo`、`reinforce_plus_plus`、`reinforce_plus_plus_baseline` | 优势估计器。`--help` 从 `relax/algorithms/spec.py` 的 `ALGORITHM_SPECS` 读取可选值。OPD 通过 `--use-opd` 和对应的 KL 或损失系数单独启用 |
| `--normalize-advantages` | flag | False | - | 是否归一化优势 |
| `--disable-grpo-std-normalization` | flag | - | - | 禁用 GRPO 标准差归一化（来自 [Dr.GRPO](https://arxiv.org/pdf/2503.20783)） |
| `--disable-rewards-normalization` | flag | - | - | 禁用 reward 归一化 |
| `--disable-compute-advantages-and-returns` | flag | - | - | 禁用优势和回报计算。用于 SFT 或自定义损失函数 |

### 损失函数

| 参数 | 类型 | 默认值 | 可选值 | 说明 |
|------|------|--------|--------|------|
| `--loss-type` | str | policy_loss | `policy_loss`, `sft`, `dpo`, `rm`, `custom_loss` | 训练损失。`policy_loss` 用于 PPO/GRPO 等 RL 训练；`sft` 用于监督微调；`dpo` 用于偏好优化；`rm` 用于训练奖励模型；`custom_loss` 需配 `--custom-loss-function-path`。详见 [离线训练配置](#离线训练配置)和 [DPO 训练](./dpo-training.md)。`sft_loss` 和 `sft-loss` 是 `sft` 的已弃用别名。 |
| `--custom-loss-function-path` | str | None | - | 自定义损失函数路径 |
| `--eps-clip` | float | 0.2 | - | PPO 裁剪范围（下界） |
| `--eps-clip-high` | float | None | - | PPO 裁剪上界。None 时等于 `--eps-clip` |
| `--eps-clip-c` | float | None | - | Dual-clip PPO 的值下界（[论文](https://arxiv.org/pdf/1912.09729)） |
| `--value-clip` | float | 0.2 | - | 值函数裁剪范围 |
| `--entropy-coef` | float | 0.0 | - | 熵损失系数 |

### PPO 参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--gamma` | float | 1.0 | PPO GAE 折扣因子 |
| `--lambd` | float | 1.0 | PPO GAE lambda |
| `--value-clip` | float | 0.2 | PPO Critic value loss 裁剪范围 |
| `--use-rollout-logprobs` | flag | False | 使用 Rollout logprobs 作为 PPO 旧策略 logprobs；当前提供的 colocate 拓扑必须启用 |

PPO 当前支持同步 colocate 模式，并要求在 `--resource` 中包含 `critic` 与 `advantages`。资源拓扑、checkpoint 一致性和 KL 约束详见 [PPO 训练](./ppo-training.md)。

### KL 散度相关

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--kl-coef` | float | 0.0 | KL 惩罚系数，用于 reward shaping。同步 PPO 会将非零值重置为 `0.0`。不能与 `--kl-loss-coef` 同时非零 |
| `--use-kl-loss` | flag | False | 为 GRPO-like 算法启用 loss-level KL；同步 PPO 会自动禁用该选项 |
| `--kl-loss-coef` | float | 0.0 | KL 惩罚系数，添加到最终策略损失中。不能与 `--kl-coef` 同时非零 |
| `--kl-loss-type` | str | k1 | `k1`, `k2`, `k3`, `low_var_kl` | KL 损失类型 |
| `--use-unbiased-kl` | flag | False | 启用无偏 KL 估计 |
| `--ref-update-interval` | int | None | 参考模型更新间隔（Rollout 步数）。None 表示不更新参考模型 |

### SAPO 参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--sapo-tau-pos` | float | 1.0 | SAPO 正优势温度 |
| `--sapo-tau-neg` | float | 1.05 | SAPO 负优势温度 |

### FIPO 参数

以下参数在 `--advantage-estimator fipo` 时生效。可选数值参数在命令行中可写为 `none`，在 YAML 中写为 `null`。此时折扣因子由半衰期推导，其余可选项关闭对应限制。详见 [FIPO 示例](../examples/algorithms.md#fipo)。

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `--fipo-decay-rate` | float | 32.0 | 以 token 位置计的半衰期，必须为正数 |
| `--fipo-gamma` | float / none | none | 直接指定 [0, 1] 内的折扣因子。0 只计当前 token，1 对整个后缀不衰减 |
| `--fipo-alpha` | float | 1.0 | 取指数前的非负缩放系数 |
| `--fipo-kl-mode` | str | k1 | 有符号对数比（`k1`）、其平方的一半（`k2`）或非负估计量 `k3` |
| `--fipo-clip-low` | float / none | 1.0 | 影响权重下界，须非负 |
| `--fipo-clip-high` | float / none | 1.2 | 影响权重上界，须非负且不低于已设置的下界 |
| `--fipo-safety-threshold` | float / none | 2.0 | 触发负优势保护的重要性比阈值，须为正数 |
| `--fipo-safety-min-weight` | float | 0.8 | 保护下界，取值范围为 [0, 1]。触发保护时，改用 `[safety_min_weight, 1.0]` 直接裁剪原始指数权重 |
| `--fipo-dual-clip` | float / none | 3.0 | 大于 1 的 Dual-Clip 系数，也用作参与过滤阈值 |
| `--disable-fipo-dual-clip-participation-mask` | flag | 关闭 | 允许高重要性比 token 参与未来 KL 累加，保留损失中的 Dual-Clip |
| `--fipo-max-future-kl` | float | 20.0 | 缩放后指数输入的正数限幅，另受数据类型的安全上限约束 |
| `--fipo-chunk-size` | int | 128 | 扫描块宽度，须为正整数。调整块宽不会截断后缀 |

### Critic 配置

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--num-critic-only-steps` | int | 0 | 仅训练 Critic 的步数 |
| `--critic-train-only` | flag | False | 仅训练 Critic 模型 |
| `--critic-load` | str | None | Critic 加载的 checkpoint。None 时等于 `--load` |
| `--critic-save` | str | None | Critic checkpoint 输出目录 |
| `--critic-lr` | float | None | Critic 学习率。None 时等于 `--lr` |
| `--critic-lr-warmup-iters` | int | 0 | Critic 模型线性预热的迭代数 |

### Off-Policy 修正

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--use-rollout-logprobs` | flag | False | 计算重要性采样比率时使用 Rollout 的 logprobs。未设置时使用 Actor 模型的 logprobs |
| `--use-tis` | flag | False | 启用 TIS（Truncated Importance Sampling）off-policy 重要性采样 |
| `--tis-clip` | float | 2.0 | 重要性采样比率的裁剪阈值上界 |
| `--tis-clip-low` | float | 0 | 重要性采样比率的裁剪阈值下界 |
| `--custom-tis-function-path` | str | None | 自定义 TIS/RS 函数路径 |
| `--custom-pg-loss-reducer-function-path` | str | None | 自定义 pg_loss reducer 函数路径。设置后 pg_loss 使用自定义 reducer，其他指标仍使用默认的 sum_of_sample_mean |

### Routing Replay 与 OPSM

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--use-routing-replay` | flag | False | 启用 Routing Replay（[论文](https://arxiv.org/abs/2507.18071)） |
| `--use-rollout-routing-replay` | flag | False | 启用 Rollout Routing Replay（[论文](https://arxiv.org/abs/2510.11370)）。启用后会自动开启 `--use-routing-replay` |
| `--use-rollout-sampling-replay` | flag | False | 启用 Sampling Replay，在 rollout 记录的 sampling mask 上计算 Actor logprob（要求 Megatron `policy_loss`、正整数 `--rollout-top-k` 和 `--sglang-sampling-backend pytorch`）。详见 [Sampling Replay](../examples/algorithms.md#sampling-replay) 和 [Replay Manager](./replay-manager.md)。 |
| `--use-opsm` | flag | False | 启用 Off-Policy Sequence Masking (OPSM) |
| `--opsm-delta` | float | 1e-4 | OPSM 阈值 |

### 其他训练选项

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--reset-optimizer-states` | flag | False | 每次 Rollout 后是否重置优化器状态 |
| `--use-rollout-entropy` | flag | False | 计算 logprobs 时是否同时计算熵。用于特殊 loss mask |
| `--get-mismatch-metrics` | flag | False | 记录训推差异。默认使用内置指标，可通过 `--custom-tis-function-path` 自定义。只有启用 `--use-tis` 才会应用回调返回的损失和掩码 |

---

## 参数冻结与选择性训练

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--only-train-params-name-list` | str (列表) | None | 要训练的参数名正则表达式列表。其余参数被冻结。不能与 `--freeze-params-name-list` 同时使用。示例：`--only-train-params-name-list experts` |
| `--freeze-params-name-list` | str (列表) | None | 要冻结的参数名正则表达式列表。其余参数保持可训练。示例：`--freeze-params-name-list embedding output_layer` |

---

## 离线训练配置

普通 SFT（`--loss-type sft`）、DPO（`--loss-type dpo`）和奖励模型训练（`--loss-type rm`）共用离线 producer/consumer 流水线。Producer 从 `--prompt-data` 读取数据，将批次写入 TransferQueue 的 `sft_<rollout_id>` 分区，再由 Megatron Actor 训练。共享的队列和 CPU 预取参数保留 `--sft-*` 名称。生成式预测、chunked logits 和异步预打包仍仅支持普通 SFT。

### 训练控制

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--eval-size` | float | None | 用于离线训练。从 `--prompt-data` 切出一份 holdout eval 集，而不是另外指定 `--eval-prompt-data`。值 <1 视为训练集的占比（例如 `0.05` → 5%）；值 ≥1 视为绝对样本数。行 ID 会用 `--seed` 随机切分一次，被预留的行会从训练池里移除，所以训练样本和 eval 样本永不重叠。与 `--eval-prompt-data` 互斥。 |
| `--sft-predict-interval` | int | None | 仅用于语言模型 SFT。每 N 个训练 step 在 eval 集上生成回答，写入 `<save>/predict/predictions_step_<rollout_id>.jsonl`，并自动启动 Rollout 角色。需要 `--save`，以及 `--eval-prompt-data` 或 `--eval-size` 中的一个评估数据源。 |
| `--sft-max-in-flight-steps` | int | None | 离线训练的 TransferQueue 缓冲深度，包含当前训练 step。设为正整数 N 时，会将 `--max-staleness` 设为 N − 1。 |
| `--sft-train-data-prefetch` | flag | False | 在 CPU 工作线程上预取离线训练下一步的原始 TransferQueue 数据。需要 `--per-rank-fetch`，且至少允许两个 in-flight step；与 `--sft-async-prepack` 互斥。 |
| `--sft-tq-timeout-minutes` | int | None | 离线 producer 等待 TransferQueue 的超时时间。默认沿用 `--distributed-timeout-minutes`；显式设置时必须为正数。 |

### 偏好训练

使用 `--loss-type dpo` 进行 DPO 训练，使用 `--loss-type rm` 训练奖励模型。保持 `--task-type causal_lm`，由损失类型选择偏好训练路径。数据格式和启动示例见 [DPO 训练](./dpo-training.md)。

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--preference-chosen-key` | str | chosen | 数据集中首选回答或对话的字段名。 |
| `--preference-rejected-key` | str | rejected | 数据集中非首选回答或对话的字段名。 |
| `--preference-max-length` | int | 1024 | 每条分支的 prompt 与 completion token 总数上限。两条分支保留相同的 prompt 后缀，且上限不能超过 `--seq-length`。 |
| `--preference-max-completion-length` | int | 512 | 每条分支的 completion token 上限。过长回答保留开头的 token，再裁剪共享 prompt 以满足 `--preference-max-length`；此值不能超过该总长度上限。 |
| `--dpo-beta` | float | 0.1 | 仅用于 DPO。缩放策略与参考模型的对数概率差值，必须为有限正数。 |
| `--dpo-reference-free` | flag | False | 仅用于 DPO。显式启用 reference-free logistic DPO；参考模型配置缺失或无效时会报错，不会自动切换到此模式。 |

`--global-batch-size` 按样本对计数。`--max-tokens-per-gpu` 计算两条完整分支的 token 数，因此共享 prompt 会计入两次。应用上述显式长度限制后，默认的 `--sft-oversize-strategy keep` 会保留仍超出预算的样本对，并将其单独放入一个微批次。其他策略见[超长样本处理](#超长样本处理)。偏好训练不支持 `--sft-predict-interval`、`--sft-chunked-logits` 或 `--sft-async-prepack`。

### 流式数据集预取

离线 producer 用自己的 `PrefetchBuffer` 预取 SFT 样本或偏好样本对，与 rollout 数据源的 `--prefetch-*` 参数互相独立。

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--sft-prefetch-buffer-size` | int | 256 | 离线数据集 PrefetchBuffer 最多缓存的样本数或偏好样本对数。设为 0 可禁用后台预取。 |
| `--sft-prefetch-chunk-size` | int | 32 | 每轮派发给预取线程池的样本数或偏好样本对数。 |
| `--sft-prefetch-num-workers` | int | 4 | 离线数据集预取的工作线程数；多模态 SFT 中也用于媒体解码。 |

### TransferQueue 分片 Producer

`RELAX_SFT_TQ_SHARDS` 控制每个 async-prepacked SFT 训练 step 生成多少个 TransferQueue 分区。这是一个实验性环境变量，便于在不增加公开 CLI 参数的情况下对 shard 数做 A/B 测试。

| 环境变量 | 类型 | 默认值 | 说明 |
|----------|------|--------|------|
| `RELAX_SFT_TQ_SHARDS` | int | 1 | SFT TransferQueue shard 数。小于等于 0 的值按 1 处理。 |

::: warning 生效条件
这个变量本身不会开启 prepack，仅在 SFT 自动选中 async prepack 时生效，否则 Relax 只使用一个分区。自动选择要求 Megatron 后端、NCCL、THD、至少两个在途 step（`--max-staleness >= 1` 或 `--sft-max-in-flight-steps >= 2`）、PP=1、CP=1、VPP 关闭，且无动态 CP、routing/indexer replay 和图片数据。per-rank fetch 自动开启，无需额外开关。
:::

当 `N > 1` 时，step `K` 使用从 `sft_K_shard_0_of_N` 到 `sft_K_shard_<N-1>_of_N` 的分区；原有的 `sft_K` 名称只会在 `N == 1` 时使用。Consumer 会等待所有 shard 分区就绪，然后从每个分区读取相同数量的样本。因此，`global_batch_size` 和每个 DP rank 的本地 batch（`global_batch_size / data_parallel_size`）都必须能被 `N` 整除。

满足条件时，Relax 会为 train batch 启动 `N` 个远端 `_SFTBatchProducerActor`。配置的 `--sft-prefetch-num-workers` 会按每个 shard `ceil(workers / N)` 分配，且每个 shard 至少有一个 worker。Eval 仍由 coordinator 本地协调：`--eval-size` 会在每个远端 producer 内使用同一份确定性的 train/eval split，coordinator 负责渲染 holdout 样本（或 `--eval-prompt-data`）并在 eval interval 推送 `sft_eval_<step>_n<N>_<i>` 分区。

遇到以下任一情况时，remote train producer 会 fallback 到本地 coordinator 路径：

- Ray 未初始化。
- 使用 `--task-type seq_cls`。
- 设置了 `--custom-dataset-class` / `--custom-dataset-class-path`。
- `--sft-oversize-strategy` 为 `skip` 或 `custom`，或者 `--sft-invalid-multimodal-strategy` 为 `skip`。

本地 fallback 仍会把 batch 拆成 `N` 个 TransferQueue 分区，但不会创建 `N` 个远端 producer actor。日志出现 `SFT remote shard producer enabled: ... shards=N ...` 才表示 remote producer 并行已生效；fallback 路径会记录 `SFT remote shard producer disabled: ...` 及具体原因。

请在 Ray 运行时环境中配置这个值，确保 producer 和 consumer 推导出相同的分区名：

```yaml
# configs/env.yaml
env_vars:
  RELAX_SFT_TQ_SHARDS: "2"
```

### 超长样本处理

SFT producer 如何处理 tokenize + 多模态展开后长度超过单卡容量（`--max-tokens-per-gpu × --context-parallel-size`）的样本。所有分支都会给每个超长样本打一条 WARNING 日志。

| 参数 | 类型 | 默认值 | 可选值 | 说明 |
|------|------|--------|--------|------|
| `--sft-oversize-strategy` | str | keep | `skip`, `keep`, `truncate_left`, `truncate_right`, `custom` | `skip` 丢弃样本；`keep` 原样返回（可能下游 OOM）；`truncate_left` 保留末尾 `capacity` 个 token；`truncate_right` 保留开头 `capacity` 个 token；`custom` 委托给 `--sft-oversize-custom-function-path`。⚠ 直接截多模态样本可能导致 `multimodal_train_inputs` 错位——需要同时裁剪媒体输入时请用 `custom`。 |
| `--sft-oversize-custom-function-path` | str | None | - | 在 `--sft-oversize-strategy custom` 时必填。指向一个 Python 可导入函数，签名为 `def truncate(tokens, loss_mask, capacity, idx) -> (tokens, loss_mask) \| None`。返回 `None` 等同于 `skip`。 |

如果希望完整保留超过打包预算的 SFT 样本，同时跳过超过 `--seq-length` 的样本，可在训练命令中加入：

```bash
--seq-length 262144 \
--use-dynamic-batch-size \
--max-tokens-per-gpu 131072 \
--sft-oversize-strategy custom \
--sft-oversize-custom-function-path relax.engine.sft.dataset.oversize.keep_within_sequence_limit
```

该策略直接读取 `--seq-length`，无需额外环境变量。CP=1 时，展开后长度超过 131072、但不超过 262144 tokens 的样本会完整保留并单独组成微批次，更长的样本会被跳过。需要满足 `0 < max_tokens_per_gpu × context_parallel_size <= seq_length`，因为未超过打包预算的样本不会进入 oversize hook。该策略保留原始 tokens 和 loss mask，但不会降低长样本本身的显存需求。

偏好训练先应用 `--preference-max-length` 和 `--preference-max-completion-length`，再使用上述选项处理超长样本对。容量按两条分支的总长度计算：`keep` 保留整对样本并单独组成一个微批次，`skip` 丢弃整对样本。

使用 `truncate_left`、`truncate_right` 或 `custom` 时，Relax 会在两条分支之间分配整对样本的预算。左截断保留相同的 prompt 后缀，右截断保留每条分支的开头。自定义函数接收超出所分配容量的分支及其容量；任一分支返回 `None` 都会丢弃整对样本。处理后，若任一分支没有参与训练的回答 token、两条回答相同，或两条分支的 prompt 不同，则会报错。

::: tip 相关数据集参数
SFT 还会用到通用的[数据配置](#数据配置)参数，特别是 `--input-key`、`--label-key`、`--conversation-key-map`（sharegpt 风格数据集）、`--multimodal-keys`、`--system-prompt`、`--tool-key`。
:::

---

## 评估配置

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--eval-interval` | int | None | 在线 RL 按 rollout 轮数计算评估间隔，离线训练按已完成的优化器 step 数计算。 |
| `--eval-rollout-start-ratio` | float [0, 1] | None | Megatron Colocate / Hybrid 的内置普通 RL 和 Agentic 采样。普通 RL 默认 1，支持并行的 Agentic 默认 0。0 立即并行，1 等评测结束。设为 0.5 时，本轮所有评测集共计完成至少一半样本才开始训练采样。按过滤后的样本数计入重复采样，按组返回时整组计数，不等待后台打分。显式设置正数时，Hybrid 不跨评测轮提前启动下一批。 |
| `--eval-prompt-data` | str (列表) | None | 评估数据集，格式：`dataset_name /path/to/data.jsonl`，可指定多对 |
| `--eval-config` | str | None | 在线 RL 的 OmegaConf YAML/JSON 评估配置，设置时覆盖 `--eval-prompt-data`。离线训练使用 `--eval-prompt-data` 或 `--eval-size`。 |
| `--eval-function-path` | str | None | 评估生成函数路径。None 时使用 `--rollout-function-path` |
| `--skip-eval-before-train` | flag | False | 是否跳过训练前的评估 |
| `--eval-input-key` | str | None | 评估数据中输入字段的 key。None 时使用 `--input-key` |
| `--eval-label-key` | str | None | 评估数据中标签字段的 key |
| `--eval-tool-key` | str | None | 评估数据中 tool 字段的 key |
| `--n-samples-per-eval-prompt` | int | 1 | 每个评估 Prompt 的采样数量 |
| `--eval-temperature` | float | None | 评估时采样温度 |
| `--eval-top-p` | float | None | 评估时 Top-p 参数 |
| `--eval-top-k` | int | None | 评估时 Top-k 参数 |
| `--eval-max-response-len` | int | None | 评估时最大响应长度 |
| `--eval-max-prompt-len` | int | None | 评估时最大 Prompt 长度 |
| `--eval-min-new-tokens` | int | None | 评估时最少新生成的 Token 数 |
| `--eval-max-context-len` | int | None | 评估时最大上下文长度。None 时等于 `--rollout-max-context-len` |

---

## Reward 配置

这些参数配置 rollout 生成样本之后的奖励计算。`--loss-type rm` 用于训练奖励模型，`--rm-type` 则选择在线 RL 使用的打分器。

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--rm-type` | str | None | 内置奖励函数或服务类型，例如规则打分器 `dapo` 或 `remote_rm` |
| `--rm-type-fallback` | str | None | 未知/缺失 Reward 类型的回退策略：`zero` 记 0 分并告警，注册名则路由到该 Reward；None 保持报错行为 |
| `--rm-type-infer` | flag | False | 无显式类型时按注册的 label matcher 推断 Reward 类型；与显式类型冲突时告警并以显式类型优先 |
| `--custom-rm-path` | str | None | 自定义 Reward 函数路径。单样本函数接收一个样本；batch/group 函数接收完整样本列表，并为每个样本返回一个结果。会绕过格式感知路由 |
| `--reward-max-concurrency` | int | 64 | 每个调用方进程内同时执行的 Reward 调用数上限。一次自定义 batch/group 调用计为一个调用 |
| `--reward-num-workers` | int | 16 | 每个同步判分池的 Ray Actor 数量。Ray 会尽量将它们分散到符合资源条件的节点。异步自定义 Reward 在调用进程内执行 |
| `--async-eval-reward-num-workers` | int | 沿用 `--reward-num-workers` | 后台评测执行同步 Reward 函数时使用的 worker 数量，最小为 1。前台执行同步判分时复用训练池。与 `--disable-eval-async-judge` 同时显式设置时，Relax 会在启动时提示该数量不生效 |
| `--reward-worker-max-concurrency` | int | 1 | 每个 worker 进程内可同时执行的同步自定义 Reward 调用数。线程安全的函数可设为大于 1 的值以启用多线程。函数若需独占进程内状态或必须在主线程执行，请使用 1 |
| `--reward-worker-startup-concurrency` | int | 16 | 每个同步判分池每批最多启动的 Actor 数量。上一批全部就绪后才提交下一批，设为 0 会一次性提交整个池 |
| `--reward-key` | str | None | Reward 函数返回 dict 时提取 reward 值的 key |
| `--eval-reward-key` | str | None | 评估时的 reward key。None 时等于 `--reward-key` |
| `--group-rm` | flag | False | 是否对整个 group 做 Reward 计算 |
| `--rm-url` | str | None | 远程 Reward 模型服务 URL（用于 `--rm-type remote_rm`） |
| `--custom-reward-post-process-path` | str | None | 自定义 reward 后处理函数路径。默认是 GRPO 的归一化处理 |
| `--custom-convert-samples-to-train-data-path` | str | None | 自定义样本到训练数据的转换函数。签名：`def convert_samples_to_train_data(args, samples) -> dict` |

如果同步自定义 Reward 主要在等待外部 Judge，并且支持多线程并发，可设置 `--reward-num-workers 96 --reward-worker-max-concurrency 2`。这样每个进程可用两个线程同时判分。要让一个调用方用满这 192 个位置，需将 `--reward-max-concurrency` 设为至少 192。

如果启用多线程的作业还调用了内置同步 Reward，Relax 会按需为内置函数创建独立的进程池。池中每个 worker 一次执行一个调用。

Agent Judge 可通过 `--group-rm --custom-rm-path package.module.score_group` 接入训练。异步回调按收到的样本顺序构建 `GroupRequest`，为每条记录分配唯一的候选 ID，并返回 `relax.engine.judges.BridgeRuntime` 的 `await runtime.evaluate(request)`。回调负责配置 provider、聚合策略并在结束时关闭 runtime。每条有效候选的 payload 须提供数值 `reward`。配置 `--reward-key` 时，使用指定字段并保留整个 payload 字典。回调未显式处理被拒绝的组时，训练奖励入口会抛出 `RewardExecutionError`。

---

## GenRM（生成式奖励模型）

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--genrm-backend` | str | `model` | 使用独立模型，或设为 `rollout` 复用框架管理的 Rollout 引擎 |
| `--genrm-model-path` | str | None | GenRM 模型路径。设置后启用 GenRM |
| `--genrm-num-gpus` | int | 1 | GenRM 使用的总 GPU 数 |
| `--genrm-num-gpus-per-engine` | int | 1 | 每个 GenRM 引擎实例的 GPU 数 |
| `--genrm-engine-config` | json | None | GenRM 引擎初始化参数。示例：`'{"dp_size": 1, "pp_size": 1, "max_total_tokens": 8192}'` |
| `--genrm-sampling-config` | json | None | GenRM 采样参数。可用 key：`temperature`（默认 0.1）、`top_p`（默认 1.0）、`top_k`（默认 -1）、`max_response_len`（默认 4096） |

使用框架管理的 Rollout 时，可以在 Megatron 全异步训练中设置 `--genrm-backend rollout`。在 `--resource` 中配置 `"genrm": [1, 0]`，专用 GenRM 模型和引擎配置留空。该模式使用首个配置的 Rollout 策略模型提供 `/generate` 和非流式 `/v1/chat/completions`，图片输入能力取决于模型。权重发布成功后开放评分，支持全量权重和合并后的 LoRA 更新。`/generate` 请求可省略 `route_key` 或使用 `__default__`。其他键返回 HTTP 422。共享评分要求所有策略引擎都收到已发布的权重。使用该后端时请关闭自动扩容，手工扩容请求会返回 HTTP 409。

标准和 Agentic 训练 rollout 记录本进程中 GenRM 客户端的调用次数 `perf/genrm_calls/sum`、HTTP 尝试次数 `perf/genrm_attempts/sum` 和耗时 `perf/genrm_time/{sum,mean,max}`。每次调用结束时计数一次，耗时以秒为单位，包含重试和退避。跨步的 Agentic 调用计入结束时所在的统计窗口。评测请求和独立 Ray RewardWorker 进程内的调用不计入这些指标。OpenAI 格式的评分请求可通过 `GenRMClient.chat_completions()` 纳入统计。Partial GenRM 只统计实际发出的分段请求，跳过重放结果。

---

## On-Policy Distillation（OPD）

| 参数 | 类型 | 默认值 | 可选值 | 说明 |
|------|------|--------|--------|------|
| `--use-opd` | flag | False | - | 启用 On-Policy Distillation。需同时指定 `--opd-type` |
| `--opd-type` | str | None | `sglang`, `megatron` | OPD 类型。`sglang`：从外部 SGLang 服务器获取教师模型的 logprobs；`megatron`：通过 `--opd-teacher-load` 加载教师模型 |
| `--opd-kl-coef` | float | 1.0 | - | OPD KL 惩罚系数 |
| `--opd-teacher-load` | str | None | - | OPD 教师模型检查点路径。`--opd-type=megatron` 时必须设置 |
| `--opd-teacher-ckpt-step` | int | None | - | OPD 教师模型检查点步数 |

---

## 容错配置

Rollout 和 ActorFwd 的局部恢复、模式默认行为、环境变量及冲突配置，见[推理服务局部自愈](./inference-recovery.md)。符合条件的训练通过现有的 `--use-fault-tolerance` 开关启用局部恢复。

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--use-fault-tolerance` | flag | False | 是否启用 Rollout 期间的容错功能 |
| `--use-health-check` | flag | False | 是否启用全局健康检查系统。Controller 的 HealthManager 监控所有服务，故障时触发自动重启 |
| `--max-global-restart` | int | 3 | 允许的最大全局重启次数。超过后训练终止。仅在 `--use-health-check` 启用时生效 |
| `--rollout-health-check-interval` | float | 30.0 | Rollout 引擎健康检查间隔（秒） |
| `--rollout-health-check-timeout` | float | 30.0 | Rollout 引擎健康检查超时时间（秒） |
| `--rollout-health-check-first-wait` | float | 0 | 开始健康检查前的初始等待时间（秒）。使用 deepgemm 时需要增大此值 |

---

## 弹性扩缩容配置

### Autoscaler

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--autoscaler-config` | str | None | Autoscaler YAML 配置文件路径。设置后启用自动扩缩容，未设置则禁用。示例：`--autoscaler-config relax/utils/autoscaler/autoscaler.yaml` |

Autoscaler YAML 配置详情请参见 [`relax/utils/autoscaler/autoscaler.yaml`](https://github.com/redai-studio/Relax/blob/main/relax/utils/autoscaler/autoscaler.yaml)。

### Scale-Out 操作参数

| 参数 | 类型 | 默认值 | 可选值 | 说明 |
|------|------|--------|--------|------|
| `--scale-out-timeout` | float | 300.0 | - | 所有扩容操作（引擎启动、连接、健康检查、权重同步等）的超时时间（秒） |
| `--scale-out-partial-success-policy` | str | rollback_all | `rollback_all`, `keep_partial` | 扩容部分成功时的策略。`rollback_all` 回滚所有引擎；`keep_partial` 保留成功的引擎 |
| `--scale-weight-sync-precheck` | bool | True | - | 扩容权重同步前跑独立 NCCL 预检查，不兼容 transport 直接 fail-closed。默认开；用 `--no-scale-weight-sync-precheck` 关闭（关闭即放弃 fail-closed 保护）。详见 [弹性 Rollout · 权重同步预检查](./elastic-rollout.md#权重同步预检查precheck) |

### Precheck 环境变量

下列环境变量用于调参与排障，均可不设（走默认）。运行时由 `relax/utils/env.py` 读取。

| 环境变量 | 类型 | 默认值 | 说明 |
|----------|------|--------|------|
| `RELAX_SCALE_WEIGHT_SYNC_PRECHECK_MIN_FREE_BYTES` | int | 536870912（512 MiB） | Stage 2 探针允许的最低空闲显存字节；低于该值返回 `INSUFFICIENT_GPU_MEMORY` 并 fail-closed。SGLang 预留 85–90% 显存，调低需谨慎（探针可能 OOM） |
| `RELAX_SCALE_WEIGHT_SYNC_PRECHECK_PORT_BASE` | int | 18000 | Stage 2 探针子进程 rendezvous 端口段下限 |
| `RELAX_SCALE_WEIGHT_SYNC_PRECHECK_PORT_MAX` | int | 20000 | Stage 2 探针子进程 rendezvous 端口段上限。**集群网络策略需放行 `[PORT_BASE, PORT_MAX]` 这段**，否则探针建连失败 → `PROBE_FAILED` |
| `RELAX_SCALE_WEIGHT_SYNC_PRECHECK_MAX_ATTEMPTS` | int | 2 | Stage 2 探针最大尝试次数 |
| `RELAX_SCALE_OUT_MAX_REASON_ITEMS` | int | 3 | 扩容失败原因在 TUI / 稳定日志里展示的最大条数 |
| `RELAX_SCALE_OUT_MAX_REASON_ITEM_LEN` | int | 120 | 单条失败原因截断长度 |
| `RELAX_SCALE_OUT_MAX_REASON_TOTAL_LEN` | int | 512 | 失败原因总截断长度（防止原始错误信息过长） |

### Scale-In 操作参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--scale-in-drain-timeout` | float | 30.0 | 等待进行中请求排空的超时时间（秒），超时后强制终止 |
| `--scale-in-shutdown-timeout` | float | 30.0 | SGLang 引擎优雅关闭的超时时间（秒），超时后使用 `ray.kill` 强制终止 |

---

## 日志与监控配置

### TensorBoard

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--use-tensorboard` | flag | False | 启用 TensorBoard 日志 |
| `--tb-project-name` | str | None | TensorBoard 日志目录。默认使用环境变量 `TENSORBOARD_DIR` |
| `--tb-experiment-name` | str | None | TensorBoard 实验名称 |

### SwanLab

在指标服务所在的环境中，根据运行模式选择一条安装命令。

```bash
# 默认离线记录或在线上报
pip install swanlab
# 本地看板模式（--swanlab-mode local）
pip install 'swanlab[dashboard]'
```

启用 `--use-metrics-service --use-swanlab` 后，指标服务按步上报指标，训练正常结束时完成写入。默认离线保存。使用在线模式时，通过指标服务的环境变量 `SWANLAB_API_KEY` 提供凭据。

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--use-swanlab` | flag | False | 启用 SwanLab |
| `--swanlab-mode` | str | offline | 可选 offline、local、online 或 cloud（等同 online） |
| `--swanlab-project` | str | None | 项目名 |
| `--swanlab-experiment-name` | str | None | 实验名 |
| `--swanlab-dir` | str | None | 运行日志目录 |

### ClearML

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--use-clearml` | flag | False | 启用 ClearML 日志 |

### Metrics Service

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--use-metrics-service` | flag | False | 启用集中化指标收集和报告服务 |
| `--timeline-dump-dir` | str | None | 时间线 trace 事件导出目录（Chrome Trace 格式）。未设置则禁用时间线追踪 |

### 日志选项

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--log-passrate` | flag | False | 启用 pass@n 通过率日志 |
| `--log-multi-turn` | flag | False | 启用多轮 Rollout 信息日志 |
| `--log-reward-category` | str | None | 记录 reward 分类统计。指定 reward dict 中的 key |

### 通知

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--notify-urls` | str | None | Apprise 通知 URL 列表（逗号分隔） |

---

## Router 配置

Relax 使用原生 SGLang router。选择 `manual` 策略可将相关请求绑定到同一 worker，以复用 prefix/KV cache。

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--sglang-router-policy` | str | None | 覆盖原生路由策略，例如 `manual`、`consistent_hashing` 或 `round_robin`；未覆盖时，原生 router 默认使用 `cache_aware` |
| `--router-assignment-mode` | str | random | `manual` 新 key 的首次分配方式：`random`、`min_load`（请求数最少）或 `min_group`（key 数最少） |
| `--router-max-idle-secs` | int | 14400 | `manual` 的 key→worker 绑定空闲超过该秒数后淘汰 |
| `--router-eviction-interval-secs` | int | 60 | 扫描并淘汰空闲绑定的间隔秒数 |

Relax 的 CUDA 镜像提供上述原生参数和默认值。使用其他环境时，需检查已安装的 `sglang-router` 是否支持 `manual` 策略及这些参数。

以下配置启用粘性路由，首次按最小负载分配 worker，并在绑定空闲 10 分钟后淘汰：

```bash
--sglang-router-policy manual \
--router-assignment-mode min_load \
--router-max-idle-secs 600
```

使用 `manual` 时，Relax 通过 `X-SMG-Routing-Key` 发送路由 key：Agentic Rollout 使用 session ID，普通 Rollout 使用 prompt-group index，缺少 group index 时回退到 session ID。新增 worker 不会重分配已有的健康绑定；请求不带 routing key 时，原生 `manual` 策略随机选择 worker。`consistent_hashing` 使用 session ID，但下述 P/D 阶段混用 `manual` 的情况除外；worker 集合变化时可能重分配部分 key。

P/D 模式下，`--router-prefill-policy` 和 `--router-decode-policy` 分别覆盖对应阶段的全局策略。任一实际生效阶段使用 `manual` 或 `consistent_hashing` 时，Relax 都会发送 affinity key。两个阶段接收同一个 `X-SMG-Routing-Key`，因此普通 Rollout 中任一阶段使用 `manual` 时，都优先使用 prompt-group key，缺少 group index 时回退到 session ID。例如，全局设为 `consistent_hashing`、prefill 覆盖为 `manual` 时，decode 也对 group key 做哈希，同一 prompt group 内的不同 session 会共享 decode affinity。这一选择保留了 manual 的 prompt-group affinity；目前不支持 prefill 按 group、decode 按 session 分别使用独立的 key。Agentic Rollout 始终使用 session ID 作为 affinity key。通过 `--sglang-config` 定义的 P/D 拓扑同样适用。

Python SlimeRouter、`--use-slime-router`、`--slime-router-*` 参数和自定义 router middleware 已移除。启动时发现旧参数会报错并提示迁移方式。请从启动脚本删除这些参数；需要粘性路由时改用上述原生参数。DeepEyes sticky 示例现比较 `manual` 与 `round_robin`，非 sticky 基线已由最小负载改为轮询策略。

启用 `--use-rollout-routing-replay`（R3）时，router 必须原样透传 `return_routed_experts` 等 `/generate` 字段。仅安装 PyPI 依赖不能满足这一要求。请使用 Relax CUDA 镜像中的 patched router，或按[源码构建说明](https://github.com/redai-studio/Relax/blob/main/docker/patch/sglang-router/README.md)安装。Relax 在启动自行管理的 R3 router 前会检查受支持的构建。外部 router 也必须具备相同的 R3 能力；客户端的本地包无法验证远端安装。

---

## 其他训练参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--train-env-vars` | json | {} | 训练进程的额外环境变量 |
| `--train-memory-margin-bytes` | int | 1GB (1024³) | 训练内存分配的预留空间 |
| `--disable-weights-backuper` | flag | - | 禁用权重备份以节省主机内存 |
| `--custom-model-provider-path` | str | None | 自定义模型 provider 函数路径 |
| `--recompute-loss-function` | flag | False | 是否重计算损失函数以节省显存 |
| `--log-probs-chunk-size` | int | -1 | 分块计算 log probs 的大小。用于节省显存 |
| `--allgather-cp` | flag | False | - |
| `--model-name` | str | None | 模型名称，用于 Megatron 到 HF 权重转换。未设置时从 `AutoConfig.from_pretrained(hf_checkpoint)` 推断 |
| `--only-load-weight` | flag | False | 参考模型和 actor fwd 仅加载权重 |
| `--rlsp-server-port` | int | 8234 | RLSP Server HTTP 端口 |
| `--custom-config-path` | str | None | 自定义参数 YAML 配置文件路径。文件中的 key-value 会覆盖已有参数 |

---

## 调试与性能分析参数

### 调试

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--debug-rollout-only` | flag | False | 仅运行 Rollout，不训练 |
| `--debug-train-only` | flag | False | 仅运行训练，不 Rollout |
| `--load-debug-rollout-data` | str | None | 加载调试用 Rollout 数据。设置后自动启用 `--debug-train-only` |
| `--load-debug-rollout-data-subsample` | float | None | 子采样部分调试 Rollout 数据以加速调试 |
| `--save-debug-rollout-data` | str | None | 保存 Rollout 数据，路径支持 `{rollout_id}` 占位符 |
| `--save-debug-train-data` | str | None | 保存训练数据，路径支持 `{rollout_id}` 占位符 |
| `--dump-details` | str | None | 导出所有训练细节用于事后分析 |
| `--check-weight-update-equal` | flag | False | 检查权重更新是否相等 |
| `--enable-cuda-memory-check` | flag | False | 在底层 NCCL 通信调用周围启用内存检查。在每次集合通信前记录可用 GPU 显存，通信失败时将内存信息附加到异常中 |

### 训练性能 Profiling

以下参数控制训练过程的 PyTorch Profiler 采集。Trace 文件默认保存到 `traces/<tb_experiment_name>/train_trace/` 目录下。

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--use-pytorch-profiler` | flag | False | 启用 PyTorch 内置 profiler 记录训练步骤的 CUDA kernel、CPU op 和通信操作（来自 Megatron） |
| `--profile-step-start` | int | 10 | 开始 profiling 的步数偏移（**inclusive**，来自 Megatron）。指从本次训练启动后的第 N 步开始采集，非绝对 rollout ID；断点续训时计数从 0 重新开始 |
| `--profile-step-end` | int | 12 | 停止 profiling 的步数偏移（**inclusive**，来自 Megatron）。含义同上。例如 start=10, end=12 会采集 step 10, 11, 12（共 3 步） |
| `--profile-target` | str (列表) | train_overall | 性能分析目标：`train_overall`、`train_actor`、`train_log_probs` |
| `--profile-with-stack` | flag | False | 在 profiler trace 中记录调用栈信息 |
| `--profile-with-memory` | flag | False | 在 profiler trace 中记录内存信息 |
| `--profile-with-flops` | flag | False | 在 profiler trace 中估算 FLOPs |

### GPU 内存 Profiling

以下参数控制 GPU 内存快照采集，用于诊断显存泄漏和 OOM 问题。Snapshot 文件可用 PyTorch Memory Viz 工具（`torch.cuda.memory._viz`）查看。

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--record-memory-history` | flag | False | 启用 CUDA 内存分配历史记录（来自 Megatron）。开启后会记录每次分配/释放的调用栈和张量信息，并在发生 OOM 时自动 dump snapshot |
| `--memory-snapshot-path` | str | snapshot.pickle | 内存快照文件名（来自 Megatron） |
| `--memory-snapshot-dir` | str | None | 内存快照保存目录。默认使用 `traces/<tb_experiment_name>/memory_snapshot` |
| `--memory-snapshot-num-steps` | int | None | 在指定步数后主动 dump 内存快照（0-indexed，即设为 3 表示在第 2 步后 dump） |
| `--memory-recorder` | str | torch | 内存记录器后端：`torch`（PyTorch 内置）、`memray`（需要 `pip install memray`） |

### 网络

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--http-proxy` | str | None | HTTP 代理地址 |
| `--use-distributed-post` | flag | False | 使用分布式 POST 请求 |

---

## 环境配置

Relax 使用 `configs/env.yaml`配置运行时环境变量：

```yaml
env_vars:
  TOKENIZERS_PARALLELISM: 'true'
  NCCL_DEBUG: 'WARN'
  CUDA_DEVICE_MAX_CONNECTIONS: '1'
  GLOO_SOCKET_IFNAME: "eth0"
  TP_SOCKET_IFNAME: "eth0"
```
