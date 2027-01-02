# Configuration Reference

The parameters are divided into three categories:

1. Megatron parameters: Relax will read all parameters defined in Megatron from the PYTHONPATH. You can configure them by passing arguments such as --tensor-model-parallel-size 2.
2. SGLang parameters: All parameters supported by the installed SGLang environment are available. These parameters must be prefixed with --sglang. For example, --mem-fraction-static should be passed as --sglang-mem-fraction-static.
3. Relax-specific parameters: Please refer to `relax/utils/arguments.py`.

For common configuration usage and examples, see the [Quick Start Guide](./quick-start.md).

---

## Cluster and Resource Configuration

### Ray Launch Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--rollout-num-gpus-per-engine` | int | 1 | GPUs per SGLang inference engine, equivalent to SGLang's `tp_size` |
| `--num-gpus-per-node` | int | 8 | GPUs per node. Set this if using fewer than 8 GPUs per node in colocate mode |
| `--resource` | json | - | Ray resource configuration in JSON format. Example: `'{"actor":[replicas, gpus], "rollout":[replicas, gpus]}'` |
| `--colocate` | flag | False | Whether to colocate inference engines and training Actors on the same GPUs. Automatically sets `--offload` to True |
| `--offload` | flag | False | Equivalent to setting both `--offload-train` and `--offload-rollout` |
| `--offload-train` | flag | None | Whether to offload training Actor to CPU during training. Always True when `--colocate` is enabled |
| `--offload-rollout` | flag | None | Whether to offload Rollout generator to CPU during training. Always True when `--colocate` is enabled |
| `--distributed-backend` | str | nccl | Distributed backend |
| `--distributed-timeout-minutes` | int | 10 | Distributed timeout in minutes |

### TransferQueue Data Queue

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--num-data-storage-units` | int | 1 | Number of TransferQueue SimpleStorageUnit actors |
| `--per-rank-fetch` (RL compatibility; automatic for SFT) | flag | RL: False / Megatron SFT: True | Let every TP/PP rank pull its own copy from TransferQueue in parallel instead of paying one rank-0 pickle + one TP/PP broadcast. Cross-rank consistency relies on the TQ sampler's `(partition_id, task_name, dp_rank, batch_index)` cache, which is PP/TP-invariant. Auto-disabled when `rollout_routed_experts` is in `data_fields` (jagged NestedTensor broadcast path is incompatible). Recommended for multi-GPU training together with `--num-data-storage-units >= TP world size`. Wins when pickle dominates `tgd_bcast_tp_time`. |
| `--max-staleness` | int | 0 | Maximum staleness for TransferQueue data system (0=on-policy) |
| `--num-iters-per-train-update` | int | 1 | Number of iterations per global batch in fully async pipeline |

---

## Training Backend and Mode

| Parameter | Type | Default | Options | Description |
|-----------|------|---------|---------|-------------|
| `--train-backend` | str | megatron | `megatron`, `fsdp`, `fsdp_turbo` | Training backend selection |
| `--turbo-config` | str | None | YAML path or inline JSON | FSDPTurbo backend configuration |
| `--qkv-format` | str | thd | `thd`, `bshd` | QKV layout for Megatron backend. Dynamic batching not supported in `bshd` mode; must specify `--micro-batch-size` |
| `--megatron-to-hf-mode` | str | raw | `raw`, `bridge` | Megatron to HF weight conversion method. `bridge` uses megatron bridge for automatic conversion |
| `--true-on-policy-mode` | flag | False | - | Whether to enable true on-policy mode |
| `--fully-async` | flag | False | - | Whether to use fully asynchronous training pipeline |

### FSDPTurbo Configuration and Supported Modes

Select this backend with `--train-backend fsdp_turbo --turbo-config <config> --colocate`. It currently supports offline SFT and synchronous colocated text GRPO. Fully async and hybrid training, critic/reference models, and standalone log-probability services are unsupported; `--kl-coef` must be `0`.

Turbo accepts only `sft` and `policy_loss`. GRPO requires SGLang DP=1, attention-DP=1 and PP=1, including engine-group overrides. Samples per rollout must not exceed `--global-batch-size`.

Trainable visual towers require matching image/video branches across ranks in each SFT microbatch.

The Turbo YAML/JSON `optimizer` section controls optimizer and LR settings; Megatron CLI optimizer flags do not override it. Explicit `warmup_steps`, including `0`, overrides `warmup_ratio`. Batch size and data paths remain CLI settings.

The following `relax_performance` selectors control Qwen4 Exp attention and gated residuals. AscendC QHC and grouped QSA require the shared training operators in the Ascend 910C image.

| Selector | Default | Other choices |
| --- | --- | --- |
| `qhc_implementation` | `native` | `triton`, `ascendc`. Both include grouped RMSNorm, so leave `grouped_rmsnorm_implementation` at `native`. |
| `qsa_indexer_implementation` | `triton` | `ascendc` selects LightningIndexer. |
| `qsa_id2mask_implementation` | `eager` | `triton` requires the AscendC indexer. Grouped QSA consumes block IDs directly. |
| `attention_implementation` | `native` | `npu` or `ascendc_grouped`. Grouped QSA requires TP=1, one batch row per forward (one document or one pack), the AscendC indexer and `skip_flash_attn_recompute: false`. Only Ulysses CP is supported. Training with gradients requires BF16 Q/K/V because the forward kernel saves FP32 output for backward. |

Grouped QSA requires `token_budget` to be a positive multiple of 4 no greater than 2,048 for all sequence lengths. Each rank can process at most 16 Q heads per KV head.

Without document packing, grouped QSA accepts one unpadded causal sequence even when prefix validation is disabled. CP1 requires a full causal mask of shape [1, 1, S, S]. Ulysses requires all tokens before cp_sequence_length to be valid and discards only the extra CP alignment tail.

Qwen4 Exp SFT supports MTP with chunked loss. GRPO supports chunked loss at CP=1 and additionally supports Ulysses CP and MTP with `relax_performance.use_packing: true`. Set TP=1, `memory.chunk_loss: true`, `memory.chunk_batch: false` and a positive `memory.chunk_loss_size`.

Local SFT packing requires MBS=1, a positive token budget and per-token loss. Length rounds support multiple packs per microbatch. Each document keeps its own attention and supervision boundaries.

`sft_length_sorted_rounds` enables synchronous length rounds. With packing enabled, `sft_greedy_packing` also enables global greedy assignment. For Qwen4 Exp RL, `use_packing` enables the identity-aware global packing plan when chunk loss is available. Each packed response is scored in its original document frame. Non-unit rollout temperature requires the temperature-aware Turbo chunk-loss head.

Packed GRPO uses one text row per sample identity and one global optimizer batch per rollout. With Ulysses CP greater than one, SFT and GRPO cap each pack at the smaller of `max_tokens_per_gpu` and the longest CP-padded document in the planning batch. This bounds the packed sequence length by the single-document peak. Similar-length documents can therefore run individually even with a larger token budget.

SFT and GRPO use the native chunked forward for a single document by default. GRPO forwards that collect entropy or replay routing use the packed path even for one document. Routing replay requires `ulysses_parallel_size: 1`. For packing with PLE, use replicated tables by removing `vp_plan` and setting `vocab_parallel_size` to 1. For multiple documents, setting both `gdn_implementation` and `causal_conv1d_implementation` to `ascendc` with `skip_gdn_recompute: false` runs a segmented GDN scan. Select `attention_implementation: ascendc_grouped` with `qsa_indexer_implementation: ascendc` and `skip_flash_attn_recompute: false` to run grouped QSA with document boundaries. Other backends process each document separately. Packed training supports MTP with the matching Turbo chunk-loss head.

The full-layer 128-NPU SFT recipe is `scripts/training/sft/run-qwen3.8-flash-next-sft-fsdp-turbo-128xnpu.sh`, using `configs/turbo_config/qwen3_8_flash_next.yaml`. Set `HF_CHECKPOINT` to the model directory and `DATA_DIR` to the directory containing training parquet files. Use `LOAD_PATH` to resume and `SAVE_INTERVAL` to override the default checkpoint interval of 5000. Per-token loss is always enabled.

For the eight-node recipe, set `MASTER_ADDR` to the head node name, `POD_NAME` to the local node name, and `HOST_IP` to the local communication IP on each node.

Build the shared Megatron and FSDPTurbo image from the repository root.

```bash
docker build -f docker/Dockerfile.npu -t relax-npu:cann92 .
```

Build from docker/Dockerfile.npu, then use --train-backend fsdp_turbo and --turbo-config to select FSDPTurbo at launch.

DCP and legacy resumes with `--load` require `lr_scheduler.pt`; older checkpoints without it fail explicitly. For fresh training, use a compatible HF model with `--hf-checkpoint`, not a DCP directory.

Turbo checkpoints restore model weights, step, optimizer (unless skipped), and scheduler state. They currently neither save nor restore Python, NumPy, PyTorch CPU, or accelerator RNG state; `--no-save-rng` and `--no-load-rng` have no effect on this backend. Training with stochastic operations such as dropout therefore does not guarantee exact equivalence to an uninterrupted run.

Failed checkpoint writes can be retried; completed step directories cannot be overwritten. PLE HF initialization requires indexed `ngram_embedding.shard_*` weights; whole-table and VP sidecar exports are unsupported.

Turbo model saving requires the driver and all training ranks to mount `--save` as the same writable shared directory, with cross-client `flock`, atomic rename and visibility after publication. NFS `nocto`, `nolock`, and `local_lock=all/flock` are rejected. Startup verifies the publication generation; saving-disabled runs create no publication lock. Lock acquisition fails after 30 seconds; process exit releases the lock automatically.

If the driver and training ranks use different UIDs, provision `.checkpoint-publication.lock` with shared-group write permission (for example, `0660`) before startup, or configure a suitable default ACL. Group write permission on the save directory alone does not ensure the lock file can be opened for writing.

---

## Checkpoint Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--hf-checkpoint` | str | None | Hugging Face model path for tokenizer, model configuration, and SGLang initialization. DPO also uses its weights for the frozen reference when `--ref-load` is omitted. |
| `--ref-load` | str | None | Reference model checkpoint path; also used to initialize training when `--load` is omitted. DPO accepts local Hugging Face or native Megatron checkpoints and falls back to `--hf-checkpoint` when this is omitted. |
| `--ref-ckpt-step` | int | None | Step to load from a native Megatron reference checkpoint. Defaults to the iteration selected by its checkpoint tracker. |
| `--load` | str | None | Actor checkpoint to initialize or resume training. For DPO, point to the saved DPO checkpoint to resume; add `--finetune` when loading a native SFT checkpoint to start a new run. |
| `--save` | str | None | Path to save model during training |
| `--save-interval` | int | None | Model save interval in steps |
| `--save-hf` | str | None | Path to save HuggingFace format model for Megatron backend. Path can include `{rollout_id}` placeholder |
| `--async-save` | flag | False | Asynchronous checkpoint saving |
| `--no-save-optim` | flag | False | Do not save optimizer state in checkpoint. Reduces checkpoint size but prevents resuming training from that checkpoint |
| `--rotate-ckpt` | flag | False | Whether to rotate checkpoints. Requires setting `--save`, `--save-interval`, and `--async-save` |
| `--max-actor-ckpt-to-keep` | int | None | Maximum number of Actor checkpoints to keep |
| `--checkpoint-engine-backend` | str | nccl | Checkpoint engine backend |
| `--critic-load` | str | None | Critic model checkpoint path. When None, equals `--load` |
| `--critic-save` | str | None | Critic model save path |

When a native Megatron checkpoint is selected, a missing iteration directory is an error rather than a fallback to HF initialization. DCP shard files are checked for missing or truncated storage before loading. A training resume requires optimizer, scheduler, and RNG state unless the corresponding reset is explicit: use `--no-load-optim` to reset the optimizer and scheduler, `--no-load-rng` to reset RNG, or `--finetune` to start a new run from native model weights. These options do not repair damaged shards. Megatron release checkpoints remain weights-only sources. HF weight initialization remains available through an explicit HF source.

Native training resume is supported for checkpoints saved with the current training runtime, using the same Megatron Core and Bridge versions and compatible model, checkpoint, and optimizer settings. To keep the training state from an older checkpoint, resume with the Relax revision and training image that saved it.

To carry the model weights forward to the current runtime, [export standard Hugging Face weights](./model-conversion.md) using the original runtime. Set both `--hf-checkpoint` and `--load` to the exported HF directory and use a new `--save` directory. This starts a new training run at iteration 0 with fresh optimizer, scheduler, RNG, and data progress.

---

## Data Configuration

### Dataset

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--prompt-data` | str | None | Training prompt dataset path |
| `--input-key` | str | input | Key for input field in dataset |
| `--label-key` | str | None | Key for label field in dataset |
| `--conversation-key-map` | json | None | JSON map that rewrites non-OpenAI conversation messages into the `{role, content}` shape SFT expects. A single flat map covers two distinct renames: **field-name rename** (applied to every message-dict key, e.g. `from`→`role`, `value`→`content`) and **role-value rename** (applied only to the value of the resulting `role` field, e.g. `human`→`user`, `gpt`→`assistant` — so message bodies that happen to contain the same words are left untouched). Only consulted when `--label-key` is unset (i.e., `--input-key` holds a full messages list). Sharegpt example: `'{"from":"role","value":"content","human":"user","gpt":"assistant"}'` |
| `--metadata-key` | str | metadata | Key for metadata field in dataset |
| `--tool-key` | str | tools | Key for tools field when applying Chat Template |
| `--apply-chat-template` | flag | False | Apply Chat Template to input as OpenAI message format |
| `--apply-chat-template-kwargs` | json | {} | Additional parameters for Chat Template |
| `--system-prompt` | str | None | Optional system prompt added before user input. Final message is `<system_prompt> + <dataset_prompt>` |
| `--rollout-shuffle` | flag | False | Whether to shuffle prompt order during Rollout |
| `--rollout-seed` | int | 42 | Random seed for Rollout, used for shuffling prompts and random sampling |
| `--use-streaming-dataset` | flag | False | Use streaming dataset to save memory |
| `--streaming-buffer-size` | int | 10000 | Buffer size for streaming dataset |
| `--prefetch-chunk-size` | int | 32 | Number of samples to dispatch to the thread-pool in each prefetch round. Larger values increase throughput but also memory pressure. Only effective when `--use-streaming-dataset` is set and the dataset contains multimodal data |
| `--prefetch-max-cached` | int | 256 | Maximum number of pre-loaded samples kept in the prefetch cache. When the cache is full the background prefetch thread pauses until consumers free space. Set to 0 to disable prefetching. Only effective when `--use-streaming-dataset` is set and the dataset contains multimodal data |
| `--prefetch-num-workers` | int | 1 | Number of parallel worker threads inside the prefetch buffer for I/O-bound media decoding (video/image). Set to 1 to serialise all decoding (safest for FFmpeg which is not fully thread-safe). Higher values increase parallelism but may trigger EAGAIN errors on some platforms. Only effective when prefetching is enabled |
| `--custom-prompt-path` | str | None | Dotted import path to a custom function that transforms the prompt before conversation/multimodal processing. Function signature: `def custom_fn(prompt, data: dict) -> prompt`. Example: `my_package.prompt_utils.add_prefix` |
| `--data-source-path` | str | `relax.engine.rollout.data_source.RolloutDataSourceWithBuffer` | Rollout data source class path |
| `--start-rollout-id` | int | None | Starting Rollout step. If not set, attempts to read from checkpoint specified by `--load` |

### Multimodal Data

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--multimodal-keys` | json | None | Multimodal data field mapping. Example: `'{"image": "image_key"}'` |
| `--use-audio-in-video` | flag | False | Whether to process audio in video |
| `--image-max-token-num` | int | None | Maximum token count for image processing. Default is 16384 if not set |
| `--image-min-token-num` | int | None | Minimum token count for image processing. Default is 4 if not set |
| `--video-min-token-num` | int | None | Minimum token count for video frame processing. Default is 128 if not set |
| `--video-max-token-num` | int | None | Maximum token count for video frame processing. Default is 768 if not set |
| `--video-fps` | float | None | Target FPS for video processing. Default is 2.0 if not set |
| `--video-fps-min-frames` | int | None | Minimum frames for video processing. Default is 4 if not set |
| `--video-fps-max-frames` | int | None | Maximum frames for video processing. Default is 768 if not set |
| `--image-resize-scale-factor` | int | None | Scale factor for image resize dimension alignment. Default uses `patch_size * spatial_merge_size` (typically 28). Set to 0 to disable alignment |
| `--audio-sample-rate` | int | None | Sample rate for audio processing. Default is 16000 if not set |
| `--frame-factor` | int | None | Frame alignment factor. Default is 2 if not set |
| `--mm-processor-pool-size` | int | 0 | Size of the multimodal processor pool. 0 (default) disables the pool and uses ThreadPoolExecutor. When set to a positive integer, creates a ProcessPoolExecutor with the specified number of workers for true parallelism without GIL contention |

---

## Rollout Configuration

### Sampling Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--num-rollout` | int | None | Total number of Rollout rounds. Choose either this or `--num-epoch` |
| `--num-epoch` | int | None | Number of training epochs. Automatically calculates `num_rollout` based on dataset size. Ignored if `--num-rollout` is also set |
| `--rollout-batch-size` | int | **Required** | Number of prompts per rollout round. Total data = `rollout-batch-size * n-samples-per-prompt` |
| `--n-samples-per-prompt` | int | 1 | Number of responses generated per prompt |
| `--rollout-temperature` | float | 1.0 | Sampling temperature for inference engine |
| `--rollout-top-p` | float | 1.0 | Top-p sampling parameter for inference engine |
| `--rollout-top-k` | int | -1 | Top-k sampling parameter for inference engine. -1 means not used |
| `--rollout-max-response-len` | int | None | Maximum response length, equivalent to SGLang's `max_tokens` |
| `--rollout-max-prompt-len` | int | None | Maximum prompt length. Filters long prompts during dataset initialization if set |
| `--rollout-max-context-len` | int | None | Maximum context length for inference engine. Should not exceed `max_position_embeddings` in HuggingFace model `config.json` |
| `--rollout-stop` | str (list) | None | Stop words for Rollout. Can be one or multiple strings |
| `--rollout-stop-token-ids` | int (list) | None | Stop token IDs for Rollout |
| `--rollout-skip-special-tokens` | flag | False | Whether to skip special tokens in responses |

### Oversampling and Dynamic Filtering

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--over-sampling-batch-size` | int | None | Sampling batch granularity. When None, uses `rollout-batch-size`. Must be >= `rollout-batch-size` |
| `--dynamic-sampling-filter-path` | str | None | Dynamic sampling filter function path. Implements filters like DAPO (e.g., excluding all-correct or all-wrong samples). Example: `relax.engine.filters.dynamic_sampling_filters.check_reward_nonzero_std` |
| `--buffer-filter-path` | str | None | Buffer filter function path. Function signature: `list[list[Sample]]` -> `list[list[Sample]]` |

### Partial Rollout

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--partial-rollout` | flag | False | Enable partial Rollout. Incomplete samples are recycled to data buffer, suitable for long response scenarios |
| `--partial-rollout-max-aborted-count` | int | None | Maximum number of times a sample can be aborted. After reaching threshold, sample is guaranteed to complete |
| `--mask-offpolicy-in-partial-rollout` | flag | False | Whether to mask previous generation in partial Rollout. When set, only on-policy generated tokens participate in training |

### Weight Update

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--update-weight-buffer-size` | int | 512MB | Buffer size for weight updates in bytes. Updates weights in chunks, useful for MoE models |
| `--update-weights-interval` | int | 1 | Weight update interval |
| `--keep-old-actor` | flag | False | Whether to keep Rollout model during training |
| `--use-shard-p2p-weight-sync` | flag | False | Enable CUDA Megatron Shard P2P weight sync for Colocate, Fully Async, and Hybrid modes (falls back to native sync if admission checks fail). See [Shard P2P Weight Sync](./shard-p2p-weight-sync.md) |
| `--shard-p2p-staging-buffer-size` | int | 128 | Per-slot fixed double-buffer size in MiB for Shard P2P (try `64` or `32` on memory-tight jobs) |
| `--check-shard-p2p-weight-consistency` | flag | False | Run a full 64-bit bitwise audit against native Bridge on initial Shard P2P sync (`v=1`) |

### External Inference Engine

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--rollout-external` | flag | False | Use external SGLang instance instead of framework-launched instance |
| `--rollout-external-engine-addrs` | str (list) | None | List of external engine addresses and ports |

### SGLang Engine Parameters

For more parameters, refer to SGLang official documentation.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--sglang-mem-fraction-static` | float | - | SGLang static memory allocation ratio |
| `--sglang-profile` | flag | False | Enable torch profiling on SGLang engines during rollout. Profile traces will be saved per rollout step |
| `--sglang-profile-steps` | int (list) | None | List of absolute rollout step IDs (0-indexed) at which to enable SGLang profiling. Takes precedence over `--sglang-profile-step-start/end`. Example: `--sglang-profile-steps 3 10 50` |
| `--sglang-profile-step-start` | int | None | Start of the rollout step range for SGLang profiling (**inclusive**, 0-indexed). Used with `--sglang-profile-step-end` to specify a contiguous range. Ignored if `--sglang-profile-steps` is set |
| `--sglang-profile-step-end` | int | None | End of the rollout step range for SGLang profiling (**inclusive**, 0-indexed). Used with `--sglang-profile-step-start` to specify a contiguous range. Ignored if `--sglang-profile-steps` is set. E.g. start=2, end=4 profiles steps 2, 3, 4 |
| `--sglang-profile-output-dir` | str | None | Output directory for SGLang profile traces. Defaults to `traces/<tb_experiment_name>/sglang_trace` |
| `--sglang-profile-num-steps` | int | 3 | Number of SGLang forward steps to profile per rollout. -1 profiles the entire rollout step until `stop_profile` is called |
| `--sglang-profile-activities` | str (list) | ["CPU", "GPU"] | Activities to profile (e.g., `CPU GPU`) |
| `--sglang-profile-by-stage` | flag | False | Profile by stage (prefill/decode) separately |
| `--sglang-profile-with-stack` | flag | False | Record call stack in profile traces |
| `--sglang-profile-record-shapes` | flag | False | Record tensor shapes in profile traces |

### Custom Rollout Functions

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--rollout-function-path` | str | `relax.engine.rollout.sglang_rollout.generate_rollout` | Rollout generation function path |
| `--custom-generate-function-path` | str | None | Custom generate function to replace default rollout generate function. Suitable for multi-turn dialogue, function calling, etc. |
| `--rollout-data-postprocess-path` | str | None | Rollout data postprocessing function, called after all data (including log_probs) is fetched. Can be used to update loss mask |
| `--custom-rollout-log-function-path` | str | None | Custom Rollout logging function |
| `--custom-eval-rollout-log-function-path` | str | None | Custom evaluation Rollout logging function |

---

## Batch Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--global-batch-size` | int | None | Global batch size. Defines sample count needed for one parameter update (optimizer.step) |
| `--micro-batch-size` | int | 1 | Micro batch size. Ignored when `--use-dynamic-batch-size` is enabled |
| `--num-steps-per-rollout` | int | None | Training steps per Rollout. Equivalent to setting GBS = `rollout_batch_size * n_samples_per_prompt / num_steps_per_rollout` |
| `--use-dynamic-batch-size` | flag | False | Enable dynamic batching. Dynamically packs samples by length so each micro-batch's total tokens approach `--max-tokens-per-gpu` limit |
| `--max-tokens-per-gpu` | int | None | Maximum tokens per GPU. Must be set when dynamic batching is enabled. Should be set to approximately `max_response_len / cp_size` when using CP |
| `--log-probs-max-tokens-per-gpu` | int | None | Maximum tokens per GPU when computing log probs. When None, equals `max-tokens-per-gpu` |
| `--balance-data` | flag | False | Use `karmarkar_karp` to balance token count across data parallel ranks on the static/seqlen-balanced path. In fully async with `--use-dynamic-batch-size`, DP token balancing is automatic through `StreamingTokenBudgetSampler`; the flag is accepted but has no additional effect. Note: different responses for the same prompt may be assigned to different training steps |

---

## Parallelism Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--tensor-model-parallel-size` | int | 1 | Tensor parallelism size |
| `--pipeline-model-parallel-size` | int | 1 | Pipeline parallelism size |
| `--sequence-parallel` | flag | False | Enable sequence parallelism |
| `--context-parallel-size` | int | 1 | Context parallelism size |
| `--expert-model-parallel-size` | int | 1 | Expert parallelism size (for MoE models) |
| `--expert-tensor-parallel-size` | int | 1 | Expert tensor parallelism size |

### Recomputation

Recomputation parameters use native Megatron parameters. For details, refer to Megatron documentation.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--recompute-granularity` | str | - | Recomputation granularity: `full`, `selective` |
| `--recompute-method` | str | - | Recomputation method: `uniform`, `block` |
| `--recompute-num-layers` | int | - | Number of layers to recompute |

---

## Optimizer Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--lr` | float | 1e-6 | Learning rate |
| `--optimizer` | str | - | Optimizer type (native Megatron parameter) |
| `--lr-decay-style` | str | - | Learning rate decay style (native Megatron parameter) |
| `--weight-decay` | float | - | Weight decay (native Megatron parameter) |
| `--adam-beta1` | float | - | Adam beta1 (native Megatron parameter) |
| `--adam-beta2` | float | - | Adam beta2 (native Megatron parameter) |
| `--clip-grad` | float | 1.0 | Gradient clipping |
| `--seed` | int | 1234 | Random seed |
| `--optimizer-cpu-offload` | flag | - | Enable CPU offload for optimizer state (native Megatron parameter) |
| `--overlap-cpu-optimizer-d2h-h2d` | flag | - | Overlap CPU optimizer D2H/H2D communication (native Megatron parameter) |
| `--use-precision-aware-optimizer` | flag | - | Use precision-aware optimizer (native Megatron parameter) |
| `--use-distributed-optimizer` | flag | - | Shard optimizer state, ZeRO-1 style (native Megatron parameter) |
| `--overlap-grad-reduce` | flag | - | Overlap backward compute with grad reduce-scatter (native Megatron parameter) |
| `--overlap-param-gather` | flag | - | Overlap reduce-scatter with next-step param all-gather; requires `--overlap-grad-reduce` (native Megatron parameter) |
| `--calculate-per-token-loss` | flag | False | Calculate loss per token (native Megatron parameter) |

### FP16 Optimizer Compatibility Defaults

| Parameter | FP16 compatibility fallback | Native non-FP16 default | Description |
|-----------|-------------------------------|--------------------------|-------------|
| `--initial-loss-scale` | `32768` | `2**32` | Initial scale used by dynamic loss scaling |
| `--min-loss-scale` | `1` | `1` | Minimum scale used by dynamic loss scaling |
| `--use-precision-aware-optimizer` / `--no-use-precision-aware-optimizer` | enabled | disabled | Enable or disable TransformerEngine's precision-aware optimizer |
| `--store-param-remainders` / `--no-store-param-remainders` | disabled | enabled | Control parameter-remainder storage in the distributed optimizer |

With dynamic FP16 loss scaling (`--loss-scale` omitted), Relax preserves its historical values for omitted options and emits one warning listing the applied fallbacks. With a static `--loss-scale`, `--initial-loss-scale` and `--min-loss-scale` are inactive, so Relax does not fill, validate, or warn about them; the two boolean optimizer options still use their FP16 compatibility fallbacks when omitted. Pass the active options explicitly to silence the warning. In dynamic mode, both scale values must be finite and greater than zero, and `--min-loss-scale` must not exceed `--initial-loss-scale`. Non-FP16 defaults come directly from Megatron's `OptimizerConfig`.

The Qwen3-4B FP16 recipe configures all four values explicitly. Extra arguments passed to the shell script are appended to the training command, so a later value can override the recipe without editing it:

```bash
bash scripts/training/text/run-qwen3-4B-fp16-8xgpu.sh \
  --initial-loss-scale 65536 \
  --min-loss-scale 2 \
  --no-use-precision-aware-optimizer \
  --store-param-remainders
```

### Optimizer Flag Compatibility

| Scenario | `--use-distributed-optimizer` | `--overlap-grad-reduce` / `--overlap-param-gather` |
|---|---|---|
| Text-only dense | ✅ | ✅ |
| Dense VL, CP = 1 | ✅ | ✅ |
| Dense VL, CP > 1 | ✅ | ❌ |
| MoE | ✅ | ❌ |

---

## Algorithm Configuration

### Advantage Estimation

| Parameter | Type | Default | Options | Description |
|-----------|------|---------|---------|-------------|
| `--advantage-estimator` | str | grpo | `grpo`, `score_centering`, `gspo`, `sapo`, `cispo`, `m2po`, `fipo`, `rloo`, `ppo`, `reinforce_plus_plus`, `reinforce_plus_plus_baseline` | Advantage estimator. `--help` reads the available choices from `ALGORITHM_SPECS` in `relax/algorithms/spec.py`. Enable OPD separately with `--use-opd` and its KL or loss coefficient |
| `--normalize-advantages` | flag | False | - | Whether to normalize advantages |
| `--disable-grpo-std-normalization` | flag | - | - | Disable GRPO standard deviation normalization (from [Dr.GRPO](https://arxiv.org/pdf/2503.20783)) |
| `--disable-rewards-normalization` | flag | - | - | Disable reward normalization |
| `--disable-compute-advantages-and-returns` | flag | - | - | Disable advantage and return computation. Used for SFT or custom loss functions |

### Loss Function

| Parameter | Type | Default | Options | Description |
|-----------|------|---------|---------|-------------|
| `--loss-type` | str | policy_loss | `policy_loss`, `sft`, `dpo`, `rm`, `custom_loss` | Training loss. `policy_loss` runs PPO/GRPO/etc.; `sft` runs supervised fine-tuning; `dpo` runs preference optimization; `rm` trains a reward model; `custom_loss` requires `--custom-loss-function-path`. See [Offline Training Configuration](#offline-training-configuration) and [DPO Training](./dpo-training.md). `sft_loss` and `sft-loss` are deprecated aliases for `sft`. |
| `--custom-loss-function-path` | str | None | - | Custom loss function path |
| `--eps-clip` | float | 0.2 | - | PPO clipping range (lower bound) |
| `--eps-clip-high` | float | None | - | PPO clipping upper bound. When None, equals `--eps-clip` |
| `--eps-clip-c` | float | None | - | Dual-clip PPO value lower bound ([paper](https://arxiv.org/pdf/1912.09729)) |
| `--value-clip` | float | 0.2 | - | Value function clipping range |
| `--entropy-coef` | float | 0.0 | - | Entropy loss coefficient |

### PPO Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--gamma` | float | 1.0 | Discount factor for PPO GAE |
| `--lambd` | float | 1.0 | Lambda for PPO GAE |
| `--value-clip` | float | 0.2 | Clipping range for PPO Critic value loss |
| `--use-rollout-logprobs` | flag | False | Use Rollout logprobs as PPO old-policy logprobs; required by the provided colocate topology |

PPO currently supports synchronous colocate mode and requires `critic` and `advantages` entries in `--resource`. See [PPO Training](./ppo-training.md) for resource topology, checkpoint consistency, and KL constraints.

### KL Divergence Related

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--kl-coef` | float | 0.0 | KL penalty coefficient for reward shaping. Synchronous PPO resets non-zero values to `0.0`. Cannot be non-zero simultaneously with `--kl-loss-coef` |
| `--use-kl-loss` | flag | False | Enable loss-level KL for GRPO-like algorithms. Synchronous PPO automatically disables this option |
| `--kl-loss-coef` | float | 0.0 | KL penalty coefficient added to the final policy loss. Cannot be non-zero simultaneously with `--kl-coef` |
| `--kl-loss-type` | str | k1 | `k1`, `k2`, `k3`, `low_var_kl` | KL loss type |
| `--use-unbiased-kl` | flag | False | Enable unbiased KL estimation |
| `--ref-update-interval` | int | None | Reference model update interval in Rollout steps. None means no update |

### SAPO Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--sapo-tau-pos` | float | 1.0 | SAPO positive advantage temperature |
| `--sapo-tau-neg` | float | 1.05 | SAPO negative advantage temperature |

### FIPO Parameters

These settings apply to `--advantage-estimator fipo`. For optional numbers, use `none` on the CLI or `null` in YAML to derive gamma from the half-life or disable the corresponding bound. See the [FIPO example](../examples/algorithms.md#fipo).

| Parameter | Type | Default | Description |
|---|---|---|---|
| `--fipo-decay-rate` | float | 32.0 | Positive half-life in token positions |
| `--fipo-gamma` | float / none | none | Override the discount in [0, 1]. Zero uses only the current token and one keeps the entire suffix at full weight |
| `--fipo-alpha` | float | 1.0 | Nonnegative multiplier applied before exponentiation |
| `--fipo-kl-mode` | str | k1 | Signed log ratio (`k1`), half its square (`k2`) or the nonnegative `k3` estimator |
| `--fipo-clip-low` | float / none | 1.0 | Nonnegative influence floor |
| `--fipo-clip-high` | float / none | 1.2 | Nonnegative influence ceiling, at least the floor when both are set |
| `--fipo-safety-threshold` | float / none | 2.0 | Positive ratio threshold for the negative-advantage safeguard |
| `--fipo-safety-min-weight` | float | 0.8 | Safety floor in [0, 1]. When triggered, the safeguard replaces the usual clipping range and clamps the raw exponential weight to `[safety_min_weight, 1.0]` |
| `--fipo-dual-clip` | float / none | 3.0 | Dual-Clip factor greater than 1, also used for participation filtering |
| `--disable-fipo-dual-clip-participation-mask` | flag | off | Include high-ratio tokens in future KL while retaining Dual-Clip in the loss |
| `--fipo-max-future-kl` | float | 20.0 | Positive bound on the scaled exponent input, subject to a dtype-safe ceiling |
| `--fipo-chunk-size` | int | 128 | Positive scan block width. Changing it preserves the full horizon |

### Critic Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--num-critic-only-steps` | int | 0 | Number of steps to train Critic only |
| `--critic-train-only` | flag | False | Train Critic model only |
| `--critic-load` | str | None | Critic checkpoint to load. When None, equals `--load` |
| `--critic-save` | str | None | Critic checkpoint output directory |
| `--critic-lr` | float | None | Critic learning rate. When None, equals `--lr` |
| `--critic-lr-warmup-iters` | int | 0 | Number of iterations for linear warmup of Critic model |

### Off-Policy Correction

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--use-rollout-logprobs` | flag | False | Use Rollout's logprobs when computing importance sampling ratio. When not set, uses Actor model's logprobs |
| `--use-tis` | flag | False | Enable TIS (Truncated Importance Sampling) off-policy importance sampling |
| `--tis-clip` | float | 2.0 | Upper clipping threshold for importance sampling ratio |
| `--tis-clip-low` | float | 0 | Lower clipping threshold for importance sampling ratio |
| `--custom-tis-function-path` | str | None | Custom TIS/RS function path |
| `--custom-pg-loss-reducer-function-path` | str | None | Custom pg_loss reducer function path. When set, pg_loss uses custom reducer while other metrics use default sum_of_sample_mean |

### Routing Replay and OPSM

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--use-routing-replay` | flag | False | Enable Routing Replay ([paper](https://arxiv.org/abs/2507.18071)) |
| `--use-rollout-routing-replay` | flag | False | Enable Rollout Routing Replay ([paper](https://arxiv.org/abs/2510.11370)). Automatically enables `--use-routing-replay` |
| `--use-rollout-sampling-replay` | flag | False | Enable Sampling Replay to compute Actor logprobs over the sampling mask recorded at rollout. Requires Megatron `policy_loss`, a positive `--rollout-top-k`, and `--sglang-sampling-backend pytorch`. See [Sampling Replay](../examples/algorithms.md#sampling-replay) and [Replay Manager](./replay-manager.md). |
| `--use-opsm` | flag | False | Enable Off-Policy Sequence Masking (OPSM) |
| `--opsm-delta` | float | 1e-4 | OPSM threshold |

### Other Training Options

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--reset-optimizer-states` | flag | False | Whether to reset optimizer state after each Rollout |
| `--use-rollout-entropy` | flag | False | Whether to compute entropy when calculating logprobs. Used for special loss mask |
| `--get-mismatch-metrics` | flag | False | Report train/rollout mismatch using built-in metrics or an optional `--custom-tis-function-path`. Only `--use-tis` applies the callback's loss and masks |

---

## Parameter Freezing and Selective Training

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--only-train-params-name-list` | str (list) | None | List of regex patterns for parameters to train. Other parameters are frozen. Cannot be used simultaneously with `--freeze-params-name-list`. Example: `--only-train-params-name-list experts` |
| `--freeze-params-name-list` | str (list) | None | List of regex patterns for parameters to freeze. Other parameters remain trainable. Example: `--freeze-params-name-list embedding output_layer` |

---

## Offline Training Configuration

Ordinary SFT (`--loss-type sft`), DPO (`--loss-type dpo`), and reward modeling (`--loss-type rm`) share the offline producer/consumer pipeline. The producer reads `--prompt-data` and writes batches to TransferQueue partitions named `sft_<rollout_id>`; the Megatron actor trains from those batches. Shared queue and CPU prefetch settings retain their `--sft-*` names. Generation prediction, chunked logits, and asynchronous prepacking remain SFT-only.

### Training Control

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--eval-size` | float | None | Offline training. Carve a held-out eval split from `--prompt-data` instead of supplying a separate `--eval-prompt-data`. A value <1 is treated as a fraction of the train dataset (e.g. `0.05` → 5%); a value ≥1 is treated as an absolute sample count. Rows are randomly split once using `--seed`, and the held-out rows are removed from the train pool so train and eval samples never overlap. Mutually exclusive with `--eval-prompt-data`. |
| `--sft-predict-interval` | int | None | Causal-LM SFT only. Every N training steps, generate answers for the eval set and write them to `<save>/predict/predictions_step_<rollout_id>.jsonl`. Starts the Rollout role automatically. Requires `--save` and exactly one eval source: `--eval-prompt-data` or `--eval-size`. |
| `--sft-max-in-flight-steps` | int | None | Offline TransferQueue buffer depth, including the current training step. A positive N sets `--max-staleness` to N − 1. |
| `--sft-train-data-prefetch` | flag | False | Prefetch the next offline training step's raw TransferQueue payload on a CPU worker. Requires `--per-rank-fetch` and at least two in-flight steps. Mutually exclusive with `--sft-async-prepack`. |
| `--sft-tq-timeout-minutes` | int | None | Timeout for the offline producer's TransferQueue waits. Defaults to `--distributed-timeout-minutes`; an explicit value must be positive. |

### Preference Training

Use `--loss-type dpo` for DPO or `--loss-type rm` to train a reward model. Keep `--task-type causal_lm`; the loss type selects the preference training path. See [DPO Training](./dpo-training.md) for data and launch examples.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--preference-chosen-key` | str | chosen | Dataset field containing the preferred response or conversation. |
| `--preference-rejected-key` | str | rejected | Dataset field containing the rejected response or conversation. |
| `--preference-max-length` | int | 1024 | Maximum prompt + completion tokens in each branch. Both branches retain the same prompt suffix. Must not exceed `--seq-length`. |
| `--preference-max-completion-length` | int | 512 | Maximum completion tokens per branch. Keeps the first tokens of longer completions, then trims the shared prompt to fit `--preference-max-length`. Must not exceed that limit. |
| `--dpo-beta` | float | 0.1 | DPO only. Finite, positive scale for the policy/reference log-probability margin. |
| `--dpo-reference-free` | flag | False | DPO only. Explicitly enable reference-free logistic DPO. Missing or invalid reference configuration raises an error instead of enabling this mode. |

`--global-batch-size` counts pairs. `--max-tokens-per-gpu` counts both complete branches, so it counts the shared prompt twice. After the explicit length limits above, the default `--sft-oversize-strategy keep` preserves any pair that exceeds this budget and places it alone in a micro-batch. See [Oversize Sample Handling](#oversize-sample-handling) for other strategies. Preference training does not support `--sft-predict-interval`, `--sft-chunked-logits`, or `--sft-async-prepack`.

### Streaming Dataset Prefetch

The offline producer uses its own `PrefetchBuffer` for SFT samples or preference pairs, independent from the rollout data source's `--prefetch-*` knobs.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--sft-prefetch-buffer-size` | int | 256 | Maximum samples or preference pairs cached by the offline dataset's PrefetchBuffer. Set to 0 to disable background prefetching. |
| `--sft-prefetch-chunk-size` | int | 32 | Samples or preference pairs dispatched to the prefetch thread pool per round. |
| `--sft-prefetch-num-workers` | int | 4 | Worker threads for offline dataset prefetching, including media decoding for multimodal SFT. |

### Sharded TransferQueue Producers

`RELAX_SFT_TQ_SHARDS` controls how many TransferQueue partitions are produced for each async-prepacked SFT train step. This is an experimental environment variable so shard counts can be A/B tested without adding a public CLI flag.

| Environment variable | Type | Default | Description |
|----------------------|------|---------|-------------|
| `RELAX_SFT_TQ_SHARDS` | int | 1 | Number of SFT TransferQueue shards. Values less than or equal to 0 are treated as 1. |

::: warning Activation requirement
This variable takes effect only when SFT automatically selects async prepacking; otherwise Relax uses one partition. Selection requires Megatron, NCCL, THD, at least two in-flight steps (`--max-staleness >= 1` or `--sft-max-in-flight-steps >= 2`), PP=1, CP=1, no VPP, no dynamic CP, no routing/indexer replay, and no image data. Per-rank fetch is automatic and needs no extra switch.
:::

With `N > 1`, step `K` uses partitions `sft_K_shard_0_of_N` through `sft_K_shard_<N-1>_of_N`; the existing `sft_K` name is used only when `N == 1`. The consumer waits until all shard partitions are ready, then reads an equal slice from each. Consequently, both `global_batch_size` and each DP-local batch (`global_batch_size / data_parallel_size`) must be divisible by `N`.

When eligible, Relax starts `N` remote `_SFTBatchProducerActor` instances for train batches. The configured `--sft-prefetch-num-workers` is distributed as `ceil(workers / N)` per shard, with at least one worker per shard. Eval is still coordinated locally: `--eval-size` uses the same deterministic train/eval split inside every remote producer, while the coordinator renders the held-out samples (or `--eval-prompt-data`) and pushes `sft_eval_<step>_n<N>_<i>` partitions at eval intervals.

Remote train producers fall back to the local coordinator path in any of these cases:

- Ray is not initialized.
- `--task-type seq_cls` is used.
- `--custom-dataset-class` / `--custom-dataset-class-path` is set.
- `--sft-oversize-strategy` is `skip` or `custom`, or `--sft-invalid-multimodal-strategy` is `skip`.

The local fallback still splits the batch into `N` TransferQueue partitions, but it does not create `N` remote producer actors. Look for `SFT remote shard producer enabled: ... shards=N ...` to confirm that remote producer parallelism is active; fallback paths log `SFT remote shard producer disabled: ...` with the reason.

Configure the value in the Ray runtime environment so the producer and consumer derive identical partition names:

```yaml
# configs/env.yaml
env_vars:
  RELAX_SFT_TQ_SHARDS: "2"
```

### Oversize Sample Handling

How the SFT producer handles samples whose tokenized + media-expanded length exceeds the per-GPU capacity (`--max-tokens-per-gpu × --context-parallel-size`). All branches log a WARNING per oversized sample.

| Parameter | Type | Default | Options | Description |
|-----------|------|---------|---------|-------------|
| `--sft-oversize-strategy` | str | keep | `skip`, `keep`, `truncate_left`, `truncate_right`, `custom` | `skip` drops the sample; `keep` returns it unchanged (may OOM downstream); `truncate_left` keeps the last `capacity` tokens; `truncate_right` keeps the first `capacity` tokens; `custom` delegates to `--sft-oversize-custom-function-path`. ⚠ Truncating multimodal samples in-place may misalign `multimodal_train_inputs` — use `custom` if you also need to trim media inputs. |
| `--sft-oversize-custom-function-path` | str | None | - | Required when `--sft-oversize-strategy custom`. Importable path to a function with signature `def truncate(tokens, loss_mask, capacity, idx) -> (tokens, loss_mask) \| None`. Returning `None` is treated as `skip`. |

To keep complete SFT samples above the packing budget but skip samples beyond `--seq-length`, add these options to the training command:

```bash
--seq-length 262144 \
--use-dynamic-batch-size \
--max-tokens-per-gpu 131072 \
--sft-oversize-strategy custom \
--sft-oversize-custom-function-path relax.engine.sft.dataset.oversize.keep_within_sequence_limit
```

This policy reads `--seq-length` directly; no additional environment variable is needed. With CP=1, samples above 131072 and up to 262144 expanded tokens stay intact in their own micro-batches; longer samples are skipped. Keep `0 < max_tokens_per_gpu × context_parallel_size <= seq_length`, because samples within the packing budget bypass the oversize hook. The policy preserves tokens and loss masks; it does not reduce the memory required by a long sample.

Preference training uses these same options after applying `--preference-max-length` and `--preference-max-completion-length`. The capacity counts both branches together: `keep` preserves the pair in its own micro-batch, while `skip` drops the whole pair.

For `truncate_left`, `truncate_right`, and `custom`, Relax divides the pair budget between the two branches. Left truncation keeps a common prompt suffix; right truncation keeps the start of each branch. A custom function receives each oversized branch and its allocated capacity; returning `None` for either branch drops the whole pair. Processing raises an error if a branch has no supervised answer tokens, the two answers become identical, or their prompts differ.

::: tip Related dataset flags
SFT also uses the general dataset flags from [Data Configuration](#data-configuration), in particular `--input-key`, `--label-key`, `--conversation-key-map` (for sharegpt-style datasets), `--multimodal-keys`, `--system-prompt`, and `--tool-key`.
:::

---

## Evaluation Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--eval-interval` | int | None | Evaluation interval in rollout rounds for online RL, or completed optimizer steps for offline training. |
| `--eval-rollout-start-ratio` | float [0, 1] | None | For built-in RL and Agentic rollout with Megatron Colocate or Hybrid. Defaults to 1 for ordinary RL and 0 for supported Agentic runs. Use 0 for immediate overlap, 1 to wait for evaluation, or 0.5 to start training generation after at least half the samples across all evaluation datasets finish. Counts include repeats after filtering. Groups count together. Background judging runs independently. An explicit positive value prevents Hybrid from starting the next batch across an evaluation boundary. |
| `--eval-prompt-data` | str (list) | None | Evaluation datasets in format: `dataset_name /path/to/data.jsonl`. Can specify multiple pairs |
| `--eval-config` | str | None | Online RL evaluation config in OmegaConf YAML/JSON format; overrides `--eval-prompt-data`. Offline training uses `--eval-prompt-data` or `--eval-size` instead. |
| `--eval-function-path` | str | None | Evaluation generation function path. When None, uses `--rollout-function-path` |
| `--skip-eval-before-train` | flag | False | Whether to skip evaluation before training |
| `--eval-input-key` | str | None | Key for input field in evaluation data. When None, uses `--input-key` |
| `--eval-label-key` | str | None | Key for label field in evaluation data |
| `--eval-tool-key` | str | None | Key for tool field in evaluation data |
| `--n-samples-per-eval-prompt` | int | 1 | Number of samples per evaluation prompt |
| `--eval-temperature` | float | None | Sampling temperature for evaluation |
| `--eval-top-p` | float | None | Top-p parameter for evaluation |
| `--eval-top-k` | int | None | Top-k parameter for evaluation |
| `--eval-max-response-len` | int | None | Maximum response length for evaluation |
| `--eval-max-prompt-len` | int | None | Maximum prompt length for evaluation |
| `--eval-min-new-tokens` | int | None | Minimum new tokens generated for evaluation |
| `--eval-max-context-len` | int | None | Maximum context length for evaluation. When None, equals `--rollout-max-context-len` |

---

## Reward Configuration

These flags configure reward computation for generated rollout samples. Use `--loss-type rm` to train a reward model; `--rm-type` selects the scorer used during online RL.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--rm-type` | str | None | Built-in reward function or service type, such as rule-based `dapo` or `remote_rm` |
| `--rm-type-fallback` | str | None | Fallback for unknown/missing reward types: `zero` scores 0.0 with a warning, a registered type name routes there. None keeps the error behavior |
| `--rm-type-infer` | flag | False | Infer the reward type from the sample label via registered matchers when no explicit type is set; conflicts warn and the explicit type wins |
| `--custom-rm-path` | str | None | Custom reward function path. A single-sample function receives one sample; a batched/group function receives the complete sample list and returns one result per sample. Bypasses format-aware routing |
| `--reward-max-concurrency` | int | 64 | Maximum concurrent reward calls in each caller process. One custom batch/group invocation counts as one call |
| `--reward-num-workers` | int | 16 | Number of Ray actors per synchronous reward pool. Ray spreads them across eligible nodes where possible. Async custom rewards run in the caller process |
| `--async-eval-reward-num-workers` | int | Inherits `--reward-num-workers` | Number of workers for synchronous reward functions during background eval (minimum 1). Inline synchronous scoring uses the training pool. If set together with `--disable-eval-async-judge`, Relax warns at startup and ignores the worker count for eval |
| `--reward-worker-max-concurrency` | int | 1 | Maximum simultaneous synchronous custom reward calls per worker process. Set above 1 to run thread-safe custom functions on separate threads. Functions that need exclusive access or the main thread require 1 |
| `--reward-worker-startup-concurrency` | int | 16 | Maximum actors per startup batch in each synchronous reward pool. Each batch must be ready before the next is submitted. Set to 0 to submit the whole pool at once |
| `--reward-key` | str | None | Key to extract reward value when reward function returns dict |
| `--eval-reward-key` | str | None | Reward key for evaluation. When None, equals `--reward-key` |
| `--group-rm` | flag | False | Whether to compute reward for entire group |
| `--rm-url` | str | None | Remote reward model service URL (for `--rm-type remote_rm`) |
| `--custom-reward-post-process-path` | str | None | Custom reward postprocessing function path. Default is GRPO normalization |
| `--custom-convert-samples-to-train-data-path` | str | None | Custom function to convert samples to training data. Signature: `def convert_samples_to_train_data(args, samples) -> dict` |

A thread-safe synchronous reward function that waits for an external judge can use `--reward-num-workers 96 --reward-worker-max-concurrency 2`. Each process can run two calls on separate threads. To let one caller use all 192 slots, set `--reward-max-concurrency` to at least 192.

When a job enables worker threads and also calls built-in synchronous rewards, Relax creates a separate pool for the built-in functions on demand. Each worker in that pool runs one call at a time.

For an agent-backed group reward, set `--group-rm --custom-rm-path package.module.score_group`. The async hook receives the sample list. Build a `GroupRequest` in that order with a unique candidate ID for each row. Return `await runtime.evaluate(request)` from a `relax.engine.judges.BridgeRuntime`. The hook owns its providers, aggregation policy and runtime lifetime. Each accepted candidate payload must have a numeric `reward` field, or the configured `--reward-key` (preserving the payload as a dict). A rejected group raises `RewardExecutionError` unless the hook handles that outcome explicitly.

---

## GenRM (Generative Reward Model)

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--genrm-backend` | str | `model` | Use a dedicated model or reuse the managed Rollout engine with `rollout` |
| `--genrm-model-path` | str | None | GenRM model path. Enables GenRM when set |
| `--genrm-num-gpus` | int | 1 | Total GPUs for GenRM |
| `--genrm-num-gpus-per-engine` | int | 1 | GPUs per GenRM engine instance |
| `--genrm-engine-config` | json | None | GenRM engine initialization parameters. Example: `'{"dp_size": 1, "pp_size": 1, "max_total_tokens": 8192}'` |
| `--genrm-sampling-config` | json | None | GenRM sampling parameters. Available keys: `temperature` (default 0.1), `top_p` (default 1.0), `top_k` (default -1), `max_response_len` (default 4096) |

Set `--genrm-backend rollout` for a fully asynchronous Megatron job with a managed Rollout service. Include the GenRM role as `"genrm": [1, 0]` in `--resource` and leave dedicated model and engine settings unset. This mode serves generation through `/generate` and non-streaming `/v1/chat/completions` using the first configured Rollout policy model, including image messages supported by that model. Shared scoring resumes after successful weight publication. This supports full-weight updates and merged LoRA. On `/generate`, omit `route_key` or use `__default__`. Other keys return HTTP 422. Shared scoring requires every policy engine to receive the published weights. Disable the autoscaler when using this backend. Manual scale-out requests return HTTP 409.

Standard and Agentic training rollouts report `perf/genrm_calls/sum`, `perf/genrm_attempts/sum`, and `perf/genrm_time/{sum,mean,max}` for client calls in the rollout process. Each completed call counts once, including all HTTP attempts and backoff time in its duration (seconds). An Agentic call that spans steps counts in the window in which it finishes. Evaluation and calls made inside separate Ray reward workers are excluded. Use `GenRMClient.chat_completions()` to include OpenAI-style Judge requests. Partial GenRM counts each dispatched chunk and skips replayed results.

---

## On-Policy Distillation (OPD)

| Parameter | Type | Default | Options | Description |
|-----------|------|---------|---------|-------------|
| `--use-opd` | flag | False | - | Enable On-Policy Distillation. Must also specify `--opd-type` |
| `--opd-type` | str | None | `sglang`, `megatron` | OPD type. `sglang`: fetch teacher model logprobs from external SGLang server; `megatron`: load teacher model via `--opd-teacher-load` |
| `--opd-kl-coef` | float | 1.0 | - | OPD KL penalty coefficient |
| `--opd-teacher-load` | str | None | - | OPD teacher model checkpoint path. Required when `--opd-type=megatron` |
| `--opd-teacher-ckpt-step` | int | None | - | OPD teacher model checkpoint step |

---

## Fault Tolerance Configuration

For local Rollout and ActorFwd recovery, including mode defaults, environment variables, and incompatible options, see [Local Inference Recovery](./inference-recovery.md). Local recovery uses the existing `--use-fault-tolerance` flag when the job meets the documented requirements.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--use-fault-tolerance` | flag | False | Whether to enable fault tolerance during Rollout |
| `--use-health-check` | flag | False | Whether to enable global health check system. Controller's HealthManager monitors all services and triggers automatic restart on failure |
| `--max-global-restart` | int | 3 | Maximum number of global restarts allowed. Training terminates after exceeding. Only effective when `--use-health-check` is enabled |
| `--rollout-health-check-interval` | float | 30.0 | Rollout engine health check interval in seconds |
| `--rollout-health-check-timeout` | float | 30.0 | Rollout engine health check timeout in seconds |
| `--rollout-health-check-first-wait` | float | 0 | Initial wait time before starting health check in seconds. Increase this value when using deepgemm |

---

## Elastic Scaling Configuration

### Autoscaler

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--autoscaler-config` | str | None | Path to autoscaler YAML configuration file. Enables autoscaling when set, disabled when not set. Example: `--autoscaler-config relax/utils/autoscaler/autoscaler.yaml` |

For autoscaler YAML configuration details, see [`relax/utils/autoscaler/autoscaler.yaml`](https://github.com/redai-studio/Relax/blob/main/relax/utils/autoscaler/autoscaler.yaml).

### Scale-Out Operation Parameters

| Parameter | Type | Default | Options | Description |
|-----------|------|---------|---------|-------------|
| `--scale-out-timeout` | float | 300.0 | - | Timeout for all scale-out operations (engine startup, connect, health check, weight sync) in seconds |
| `--scale-out-partial-success-policy` | str | rollback_all | `rollback_all`, `keep_partial` | Policy for partial success during scale-out. `rollback_all` reverts all engines on any failure; `keep_partial` keeps successfully scaled engines |
| `--scale-weight-sync-precheck` | bool | True | - | Run an independent NCCL precheck before scale-out weight sync; fail-closed on incompatible transport. On by default; disable with `--no-scale-weight-sync-precheck` (disabling drops the fail-closed protection). See [Elastic Rollout · Weight Sync Precheck](./elastic-rollout.md#weight-sync-precheck) |

### Precheck Env Vars

These environment variables are for tuning and troubleshooting; all are optional (defaults shown). Read at runtime by `relax/utils/env.py`.

| Env var | Type | Default | Description |
|----------|------|--------|------|
| `RELAX_SCALE_WEIGHT_SYNC_PRECHECK_MIN_FREE_BYTES` | int | 536870912 (512 MiB) | Minimum free GPU memory (bytes) for the Stage 2 probe; below it the probe returns `INSUFFICIENT_GPU_MEMORY` and fails closed. SGLang reserves 85–90% of VRAM; lowering this risks probe OOM. |
| `RELAX_SCALE_WEIGHT_SYNC_PRECHECK_PORT_BASE` | int | 18000 | Lower bound of the Stage 2 probe subprocess rendezvous port range |
| `RELAX_SCALE_WEIGHT_SYNC_PRECHECK_PORT_MAX` | int | 20000 | Upper bound of the Stage 2 probe subprocess rendezvous port range. **Cluster network policy must allow `[PORT_BASE, PORT_MAX]`**, otherwise the probe cannot connect → `PROBE_FAILED` |
| `RELAX_SCALE_WEIGHT_SYNC_PRECHECK_MAX_ATTEMPTS` | int | 2 | Max attempts for the Stage 2 probe |
| `RELAX_SCALE_OUT_MAX_REASON_ITEMS` | int | 3 | Max number of scale-out failure reasons surfaced in the TUI / stable log |
| `RELAX_SCALE_OUT_MAX_REASON_ITEM_LEN` | int | 120 | Truncation length per failure reason |
| `RELAX_SCALE_OUT_MAX_REASON_TOTAL_LEN` | int | 512 | Total truncation length for failure reasons (prevents excessively long raw-error output) |

### Scale-In Operation Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--scale-in-drain-timeout` | float | 30.0 | Timeout to wait for in-flight requests to drain before force-aborting (seconds) |
| `--scale-in-shutdown-timeout` | float | 30.0 | Timeout for graceful SGLang engine shutdown; `ray.kill` is used if exceeded (seconds) |

---

## Logging and Monitoring Configuration

### TensorBoard

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--use-tensorboard` | flag | False | Enable TensorBoard logging |
| `--tb-project-name` | str | None | TensorBoard log directory. Defaults to environment variable `TENSORBOARD_DIR` |
| `--tb-experiment-name` | str | None | TensorBoard experiment name |

### SwanLab

Choose one installation command for the metrics service environment.

```bash
# Offline logging (default) or online tracking
pip install swanlab
# Local dashboard (--swanlab-mode local)
pip install 'swanlab[dashboard]'
```

With `--use-metrics-service --use-swanlab`, the service reports buffered metrics by step and flushes the run when training completes. The default mode is offline. For online tracking, provide `SWANLAB_API_KEY` in the metrics service environment.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--use-swanlab` | flag | False | Enable SwanLab |
| `--swanlab-mode` | str | offline | Choose offline, local, online, or cloud (alias for online) |
| `--swanlab-project` | str | None | Project name |
| `--swanlab-experiment-name` | str | None | Run name |
| `--swanlab-dir` | str | None | Run log directory |

### ClearML

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--use-clearml` | flag | False | Enable ClearML logging |

### Metrics Service

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--use-metrics-service` | flag | False | Enable centralized metrics collection and reporting service |
| `--timeline-dump-dir` | str | None | Timeline trace event export directory (Chrome Trace format). Timeline tracing disabled if not set |

### Logging Options

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--log-passrate` | flag | False | Enable pass@n pass rate logging |
| `--log-multi-turn` | flag | False | Enable multi-turn Rollout information logging |
| `--log-reward-category` | str | None | Log reward category statistics. Specify key in reward dict |

### Notifications

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--notify-urls` | str | None | Apprise notification URL list (comma-separated) |

---

## Router Configuration

Relax uses the native SGLang router. Use `manual` to keep related requests on the same worker and reuse its prefix/KV cache.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--sglang-router-policy` | str | None | Override the native router policy, for example `manual`, `consistent_hashing`, or `round_robin`. Without an override, the native router defaults to `cache_aware` |
| `--router-assignment-mode` | str | random | Initial worker selection for a new `manual` routing key: `random`, `min_load` (fewest requests), or `min_group` (fewest keys) |
| `--router-max-idle-secs` | int | 14400 | Evict a `manual` key-to-worker binding after this many idle seconds |
| `--router-eviction-interval-secs` | int | 60 | Interval between idle-binding eviction scans |

These native options and defaults are available in Relax's CUDA images. With another environment, check that its installed `sglang-router` provides the `manual` policy and these options.

For sticky routing with least-load initial assignment and a 10-minute idle timeout, use:

```bash
--sglang-router-policy manual \
--router-assignment-mode min_load \
--router-max-idle-secs 600
```

Relax sends `X-SMG-Routing-Key` for `manual` requests: Agentic Rollout uses the session ID; standard Rollout uses the prompt-group index, falling back to the session ID when no group index is available. A healthy binding stays in place when workers are added. Without a routing key, the native `manual` policy selects a worker randomly. `consistent_hashing` uses the session ID unless a P/D stage uses `manual`, as described below, and can redistribute some keys when the worker set changes.

In P/D mode, `--router-prefill-policy` and `--router-decode-policy` each override the global policy for their stage. Relax sends the affinity key when either effective stage uses `manual` or `consistent_hashing`. Both stages receive the same `X-SMG-Routing-Key`, so standard Rollout gives priority to the prompt-group key whenever either stage uses `manual`, falling back to the session ID when no group index is available. For example, with global `consistent_hashing` and a prefill `manual` override, decode also hashes the group key: different sessions in one prompt group share decode affinity. This preserves manual prompt-group affinity; independent group-based prefill and session-based decode keys are not supported. Agentic Rollout always uses its session ID for affinity. These rules also apply to P/D topology defined through `--sglang-config`.

The Python SlimeRouter, `--use-slime-router`, `--slime-router-*` options, and custom router middleware have been removed. Launches containing the removed flags fail with migration instructions. Remove them from launch scripts; use the native options above for sticky routing. The DeepEyes sticky example now compares `manual` against `round_robin`; its non-sticky baseline no longer uses least-load routing.

With `--use-rollout-routing-replay` (R3), the router must preserve raw `/generate` fields such as `return_routed_experts`. The stock PyPI dependency alone does not meet this requirement. Use the patched router from Relax's CUDA images or follow the [source build instructions](https://github.com/redai-studio/Relax/blob/main/docker/patch/sglang-router/README.md). Relax checks the supported build before launching a managed R3 router. An external router must provide the same R3 capability; its installation cannot be verified from the client's local package.

---

## Other Training Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--train-env-vars` | json | {} | Additional environment variables for training process |
| `--train-memory-margin-bytes` | int | 1GB (1024³) | Reserved space for training memory allocation |
| `--disable-weights-backuper` | flag | - | Disable weight backup to save host memory |
| `--custom-model-provider-path` | str | None | Custom model provider function path |
| `--recompute-loss-function` | flag | False | Whether to recompute loss function to save VRAM |
| `--log-probs-chunk-size` | int | -1 | Chunk size for computing log probs. Used to save VRAM |
| `--allgather-cp` | flag | False | - |
| `--model-name` | str | None | Model name for Megatron to HF weight conversion. Inferred from `AutoConfig.from_pretrained(hf_checkpoint)` if not set |
| `--only-load-weight` | flag | False | Reference model and actor fwd only load weights |
| `--rlsp-server-port` | int | 8234 | RLSP Server HTTP port |
| `--custom-config-path` | str | None | Custom parameter YAML config file path. Key-value pairs in file override existing parameters |

---

## Debug & Profiling Parameters

### Debug

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--debug-rollout-only` | flag | False | Run Rollout only, no training |
| `--debug-train-only` | flag | False | Run training only, no Rollout |
| `--load-debug-rollout-data` | str | None | Load debug Rollout data. Automatically enables `--debug-train-only` when set |
| `--load-debug-rollout-data-subsample` | float | None | Subsample debug Rollout data to accelerate debugging |
| `--save-debug-rollout-data` | str | None | Save Rollout data. Path supports `{rollout_id}` placeholder |
| `--save-debug-train-data` | str | None | Save training data. Path supports `{rollout_id}` placeholder |
| `--dump-details` | str | None | Export all training details for post-hoc analysis |
| `--check-weight-update-equal` | flag | False | Check if weight updates are equal |
| `--enable-cuda-memory-check` | flag | False | Enable memory check around low-level NCCL communication calls. Logs available GPU memory before each collective and attaches memory info to exceptions on failure |

### Training Performance Profiling

These parameters control the PyTorch Profiler for training steps. Trace files are saved to `traces/<tb_experiment_name>/train_trace/` by default.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--use-pytorch-profiler` | flag | False | Enable PyTorch's built-in profiler to record CUDA kernels, CPU ops, and communication during training (from Megatron) |
| `--profile-step-start` | int | 10 | Step offset at which to start profiling (**inclusive**, from Megatron). Counts from 0 since the current training launch, not absolute rollout ID; resets on checkpoint resumption |
| `--profile-step-end` | int | 12 | Step offset at which to stop profiling (**inclusive**, from Megatron). Same counting semantics as above. E.g. start=10, end=12 profiles steps 10, 11, 12 (3 steps) |
| `--profile-target` | str (list) | train_overall | Profiling targets: `train_overall`, `train_actor`, `train_log_probs` |
| `--profile-with-stack` | flag | False | Record stack information in profiler traces |
| `--profile-with-memory` | flag | False | Record memory information in profiler traces |
| `--profile-with-flops` | flag | False | Estimate FLOPs in profiler traces |

### GPU Memory Profiling

These parameters control GPU memory snapshot collection for diagnosing memory leaks and OOM issues. Snapshot files can be viewed with PyTorch Memory Viz tools (`torch.cuda.memory._viz`).

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--record-memory-history` | flag | False | Enable CUDA memory allocation history recording (from Megatron). Records call stacks and tensor info for each allocation/deallocation, and auto-dumps a snapshot on OOM |
| `--memory-snapshot-path` | str | snapshot.pickle | Memory snapshot filename (from Megatron) |
| `--memory-snapshot-dir` | str | None | Memory snapshot output directory. Defaults to `traces/<tb_experiment_name>/memory_snapshot` |
| `--memory-snapshot-num-steps` | int | None | Proactively dump a memory snapshot after the specified number of steps (0-indexed, i.e., setting 3 means dump after step 2) |
| `--memory-recorder` | str | torch | Memory recorder backend: `torch` (PyTorch built-in), `memray` (requires `pip install memray`) |

### Network

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--http-proxy` | str | None | HTTP proxy address |
| `--use-distributed-post` | flag | False | Use distributed POST requests |

---

## Environment Configuration

Relax uses `configs/env.yaml` to configure runtime environment variables:

```yaml
env_vars:
  TOKENIZERS_PARALLELISM: 'true'
  NCCL_DEBUG: 'WARN'
  CUDA_DEVICE_MAX_CONNECTIONS: '1'
  GLOO_SOCKET_IFNAME: "eth0"
  TP_SOCKET_IFNAME: "eth0"
```
