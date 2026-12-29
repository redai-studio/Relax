# GLM-5.3-Flash Full-Parameter SFT on 910C

Full-parameter 45-layer GLM-5.3-Flash multimodal SFT runs on 8x 910C hosts (64 physical cards / 128 logical dies) using `configs/turbo_config/glm5_3_flash/128die.yaml` (`model.num_hidden_layers: 45`). The full model has ~313.89B parameters: 45 language layers (3 dense + 42 sparse MoE layers with `hidden_size=4096`, `intermediate_size=12288`, `moe_intermediate_size=2048`, 288 routed experts, 34 KDA + 11 DSA layers) and ~0.56B frozen vision + projection parameters under `model.visual.*`.

## Environment

Start from the Torch 2.13 / CANN 9.2 / FSDPTurbo 26.2.0 NPU image (`/root/FSDPTurbo`, which includes `fsdp_turbo.models.glm5_next`). No in-place patch to `FSDPTurbo` is required: Relax bridges FSDPTurbo's NPU KDA dispatch to the image's `fla` / `fla_npu` AscendC kernels at runtime and enables `Glm5NextTextExperts.use_fused_clipped_swiglu` when CANN's `cann_ops_nn` package is on `PYTHONPATH`.

## Parallelism and Memory Layout (8 Hosts x 16 Dies = 128 Dies)

Because `288` routed experts is not divisible by `128` or `64`, `configs/turbo_config/glm5_3_flash/128die.yaml` combines 128-way FSDP with 2D expert parallelism (`EP=16`, `E-FSDP=8`, `EDP=1`):

- **Intra-node EP + cross-node E-FSDP**: Relax sorts PACK placement bundles by `(node_ip, device_id)` (`relax/distributed/ray/placement_group.py`) and FSDPTurbo orders the expert mesh as `(edp, efsdp, ep)`. When each of the 8 hosts registers 16 NPUs, every 16-rank `EP` group maps to a single host over HCCS (`18` routed experts per logical die, ~0.84 GiB/layer active BF16 HBM), while `E-FSDP=8` shards `gate_up_proj` (`[E, 4096, 4096]`) and `down_proj` (`[E, 4096, 2048]`) along dim 1 across the 8 hosts (~583.6 GiB/host CPU offload for FP32 master weights, grads, and Adam moments).
- **Recompute input offloading**: `memory.recompute_plan` enables native FSDPTurbo checkpoint boundary offloading (`swap_inputs: true`, `flatten_inputs: true`, `apply_modules: [model.language_model.layers.{*}]`) paired with `memory.swap_plan` (`capacity_mb: 1024`, `keep_rate: 0.0`, `enable_prefetch: false`, `eviction_policy: fifo`, `pin_memory: false`), offloading the 45-layer mHC (`hc_mult=4`, ~1 GiB/layer at 32K) recompute inputs to host DDR while `FSDPTurboTrainRayActor` drives `turbo.swap_manager.step_end()` after each training step.
- **Frozen visual exclusion**: `model.visual.*` is frozen via `--freeze-params-name-list '^model[.]visual[.]'`, replicated in BF16 on each NPU, and dynamically excluded from FSDP collectives (`_exclude_frozen_visual_from_fsdp`) so image-bearing and text-only microbatches execute independently across ranks.
- **No MTP draft or auxiliary router loss**: `build_glm5_next_turbo` forces `num_nextn_predict_layers=0`, `index_share_for_mtp_iteration=False`, `output_router_logits=False`, and `router_aux_loss_coef=0.0`, and verifies that no MTP draft parameters (`layers.45.*`) are materialized.

## Run from the Relax Root

Start a single externally managed Ray cluster across all 8 hosts (one head on the primary node, seven workers joining the head, each registering 16 NPUs), then submit once from the head node.

Set `HF_CHECKPOINT` to the full 45-layer GLM-5.3-Flash BF16 checkpoint directory containing its tokenizer, processor, and `chat_template.jinja`. The sharded weight loader accepts both official unfused HuggingFace checkpoints (`q/k/v_proj`, `gate/up_proj`, per-expert `experts.{e}.*`, `hc_*`) and pre-fused FSDPTurbo checkpoints, reading only each rank's local FSDP/EP/E-FSDP slices and skipping unused MTP draft keys (`layers.45.*`).

Set `DATA_PATH` to an OpenSearch-VL JSONL or Parquet file with `messages`, `images`, and optional `tools`.

```bash
export HF_CHECKPOINT=/path/to/GLM-5.3-Flash-BF16
export DATA_PATH=/path/to/opensearch_vl/32k/train.jsonl
export RELAX_ENTRYPOINT_MODE=external
export MASTER_ADDR="${MASTER_ADDR:?Set MASTER_ADDR to the Ray head node IP}"
# Network interface names are host-specific; set NIC to the inter-node interface on your hosts.
export NIC="${NIC:?Set NIC to your host inter-node interface name}"
export HCCL_SOCKET_IFNAME="$NIC" GLOO_SOCKET_IFNAME="$NIC" TP_SOCKET_IFNAME="$NIC"

script=scripts/training/sft/run-glm5.3-flash-sft-fsdp-turbo-128xnpu.sh
DRY_RUN=1 bash "$script"

# Short smoke run (no checkpoint saved unless --save and --save-interval are passed)
NUM_STEPS=5 bash "$script"

# Full 1-epoch run saving model weights at the final step (omit --no-save-optim for resumable optimizer checkpoints)
bash "$script" --save /path/to/save_dir --save-interval 1000 --no-save-optim

# OpenSearch-VL parity run (explicitly opt into the JSON <tool_call> / <|user|> template override)
OPENSEARCH_TOOL_TEMPLATE=1 bash "$script" --save /path/to/save_dir --save-interval 1000 --no-save-optim
```

## Key Defaults and Options

- **Batching and optimization**: Global batch size `128`, `--micro-batch-size 1`, `32,768` max sequence length, `--data-pad-size-multiplier 2048`, `--calculate-per-token-loss`, `--balance-data`, `--seed 42`, constant LR `1e-5` (`lr == min_lr == 1e-5` with `CosineAnnealingLR`), AdamW `(0.9, 0.999)`, `clip_grad=1.0`, fused CPU AdamW (`relax_performance.adamw_fused: true`), and `pin_memory: false`.
- **Megatron-aligned AdamW parameter grouping**: Judged from original unsharded parameter shapes so 1D parameters and `*.bias` receive `weight_decay=0.0`, remaining trainable weights receive `weight_decay=0.01`, and frozen parameters are excluded.
- **Supervised-position chunked CE**: `lm_head` projects all supervised prediction positions (`targets != -100`) in one forward pass and computes FP32 cross-entropy in chunks (peak logits memory still scales with the microbatch's supervised token count). Setting `SFT_LOGITS_CHUNK_SIZE=1024` (default in the 128-die script) passes `--sft-chunked-logits --sft-logits-chunk-size 1024`, chunking post-projection FP32 CE in 1024-row blocks; setting `SFT_LOGITS_CHUNK_SIZE=""` keeps the 4096-row default.
- **Chat template override**: By default (`OPENSEARCH_TOOL_TEMPLATE=0`) the launcher keeps the checkpoint's native chat template (`{"reasoning_effort":"high","clear_thinking":false,"enable_thinking":true}`). Set `OPENSEARCH_TOOL_TEMPLATE=1` to opt into the OpenSearch-VL JSON `<tool_call>` / `<|user|>` template rewrite (requires `$HF_CHECKPOINT/chat_template.jinja`), or pass `CHAT_KWARGS_FILE=/path/to/chat_kwargs.json` / `APPLY_CHAT_TEMPLATE_KWARGS` for a custom payload.
- **Checkpointing, step cap, and submission ID**: Checkpointing is off by default for 314B runs; pass `--save <dir> --save-interval <steps>` (plus `--no-save-optim` for weights-only final DCP checkpoints, since Relax also saves on the final step). Omit `NUM_STEPS` to run `--num-epoch "${NUM_EPOCH:-1}"` end to end, or set `NUM_STEPS=5` for a short smoke check. Set `SUBMISSION_ID` to assign an explicit Ray job submission ID.
- **External cluster safety guard**: The launcher requires `RELAX_ENTRYPOINT_MODE` to be an external cluster mode (`external`, `ray-job`, `spmd-multinode`, or `npu-multinode`, rejecting `local` or unset) together with `MASTER_ADDR` or `RAY_ADDRESS` and refuses to fall back to local process cleanup.

## Multimodal Colocate RL (GRPO + R3) on 910C

Full-parameter 45-layer GLM-5.3-Flash multimodal colocate GRPO with Rollout Routing Replay (R3) runs on the same 8-host 128-Die Ascend 910C topology (`FSDP=128`, `EP=16`, `E-FSDP=8` actor colocated with 8x `TP=16` SGLang NPU rollout engines) using `configs/turbo_config/glm5_3_flash/128die_rl_openr1mm_r3.yaml` and `scripts/training/multimodal/run-glm5.3-flash-openr1mm-fsdp-turbo-128xnpu-colocate-r3.sh`:

```bash
export HF_CHECKPOINT=/path/to/GLM-5.3-Flash-BF16
export SPLIT_DIR=/path/to/openr1mm/split
export RELAX_ENTRYPOINT_MODE=external
export MASTER_ADDR="${MASTER_ADDR:?Set MASTER_ADDR to the Ray head node IP}"
export NIC="${NIC:?Set NIC to your host inter-node interface name}"
export HCCL_SOCKET_IFNAME="$NIC" GLOO_SOCKET_IFNAME="$NIC" TP_SOCKET_IFNAME="$NIC"

script=scripts/training/multimodal/run-glm5.3-flash-openr1mm-fsdp-turbo-128xnpu-colocate-r3.sh
DRY_RUN=1 bash "$script"
NUM_ROLLOUT=5 EVAL_INTERVAL=0 bash "$script"
```

- **RL weight export & Unified Shard P2P**: Exports fused FSDPTurbo parameters (`qkv_proj`, `conv1d`, `gate_up_proj`, `forget_gate.*`, `attn_hc.*`/`ffn_hc.*`, and `.e_score_correction_bias` buffers) back to HuggingFace/SGLang names through Unified Shard P2P (HIXL) for direct transfers and the native fallback stream for dense/KDA-conv/0D tensors, pairs MLA `q_a_proj` + `kv_a_proj_with_mqa` atomically per chunk for SGLang `fuse_qkv_a_proj=True`, preserves FP32 sync tensors (`A_log`, `dt_bias`, `hc_*_base/scale`, `e_score_correction_bias`), and refreshes NPU KDA/GDN `_conv_weights_t` caches after each weight update. On TP-only (`ep_size=1`) rollout topologies, routed 3D experts require Unified Shard P2P direct transfer and configurations or plans that would materialize full expert layers via native `full_tensor()` (such as native-only sync, `--check-shard-p2p-weight-consistency`, or a plan leaving routed experts on fallback) are rejected before any weights are written.
- **R3 routing replay & `--true-on-policy-mode`**: Replays rollout top-k routed expert IDs on `Glm5NextTextTopkRouter` while keeping FP32 sigmoid gate weights differentiable, and supports `--true-on-policy-mode` to reuse the single training forward's log-probs inline without a redundant pre-training log-prob pass.
- **Verified NPU runtime knobs**: Enables Ascend 910C runtime settings (`ASCEND_USE_FIA=1`, `HCCL_OP_EXPANSION_MODE=AIV`, `STREAMS_PER_DEVICE=32`, `SGLANG_SET_CPU_AFFINITY=1`, `SGLANG_NPU_FUSED_MOE_MODE=1`, `TORCH_NPU_DEVICE_CAPABILITY=8.0`, `SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=1`) and propagates them cleanly to Ray Serve rollout actors via `engine_env.py`.
