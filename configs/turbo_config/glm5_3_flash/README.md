# GLM-5.3-Flash SFT on 910C

Default single-host mode uses one 910C host (8 physical cards x 2 dies = 16 logical devices) with sufficient host RAM for CPU offload. An opt-in dual-host mode uses two 910C hosts (16 physical cards / 32 logical devices) via `configs/turbo_config/glm5_3_flash/32die.yaml`. The full GLM-5.3-Flash text model has 45 layers (`hidden_size=4096`, `intermediate_size=12288`, `moe_intermediate_size=2048`, 288 routed experts). A 16-layer reduced BF16 checkpoint has ~99.01B parameters (3 dense layers, 13 sparse MoE layers with 288 routed experts, and a ~0.37B frozen vision tower). With CPU offload, FP32 master weights, gradients and two Adam moments for the ~98.6B trainable language-model parameters take about 1.44 TiB across the host. Full 45-layer training needs a multi-node parallelism plan.

## Environment

Start from the Torch 2.13 / CANN 9.2 / FSDPTurbo 26.2.0 NPU image (`/root/FSDPTurbo`, which includes `fsdp_turbo.models.glm5_next`). No in-place patch to `FSDPTurbo` is required: Relax bridges FSDPTurbo's NPU KDA dispatch to the image's `fla` / `fla_npu` AscendC kernels at runtime and enables `Glm5NextTextExperts.use_fused_clipped_swiglu` when CANN's `cann_ops_nn` package is on `PYTHONPATH`.

## Run from the Relax root

Set `HF_CHECKPOINT` to an indexed (or single-file) GLM-5.3-Flash BF16 checkpoint directory containing its tokenizer, processor, and `chat_template.jinja`. The sharded weight loader accepts both official unfused HuggingFace checkpoints (`q/k/v_proj`, `gate/up_proj`, per-expert `experts.{e}.*`, `hc_*`) and pre-fused FSDPTurbo checkpoints, reading only each rank's local FSDP/EP slices.

Set `DATA_PATH` to an OpenSearch-VL JSONL or Parquet file with `messages`, `images`, and optional `tools`.

```bash
export HF_CHECKPOINT=/path/to/GLM-5.3-Flash-BF16-16L
export DATA_PATH=/path/to/opensearch_vl/32k/train.jsonl
script=scripts/training/sft/run-glm5.3-flash-sft-fsdp-turbo-16xnpu.sh
DRY_RUN=1 bash "$script"
# Only on a dedicated host. The local NPU entrypoint cleans up existing processes.
NUM_STEPS=14 bash "$script"
```

Defaults match the 16-layer H800 SFT alignment recipe:

- Global batch size `128`, `--micro-batch-size 1`, `32,768` max sequence length, `--calculate-per-token-loss`, `--balance-data`, `--seed 42`.
- Constant learning rate `1e-5` (`lr == min_lr == 1e-5` with `CosineAnnealingLR`), AdamW `(0.9, 0.999)`, `clip_grad=1.0`, fused CPU AdamW (`relax_performance.adamw_fused: true`), and `pin_memory: false`.
- Megatron-aligned AdamW parameter grouping judged from original unsharded shapes: 1D parameters and `*.bias` use `weight_decay=0.0`, remaining trainable weights use `weight_decay=0.01`, and frozen parameters are excluded (`241` decay, `149` no-decay, and `347` frozen vision tensors on the 16-layer checkpoint).
- Vision tower (`model.visual.*`) is frozen, replicated in BF16 on each NPU, and excluded from FSDP collectives so image-bearing and text-only microbatches can run independently across ranks.
- `lm_head` projects only supervised prediction positions (`targets != -100`) and computes cross-entropy in FP32 chunks.
- Set `OPENSEARCH_TOOL_TEMPLATE=0` (or pass `APPLY_CHAT_TEMPLATE_KWARGS`) to disable the OpenSearch-VL JSON `<tool_call>` template override.

## Expert FSDP

To test Expert FSDP on 16 logical devices, copy `configs/turbo_config/glm5_3_flash/16die.yaml`, update `distributed` as below, and point `TURBO_CONFIG` to the copy:

```yaml
expert_parallel_size: 8
expert_fully_shard_parallel_size: 2
expert_data_parallel_size: 1
```

EP partitions the 288 routed experts along dim 0, while Expert FSDP partitions `gate_up_proj` (`[E, 4096, 4096]`) and `down_proj` (`[E, 4096, 2048]`) along dim 1. Choose an `expert_fully_shard_parallel_size` that divides `4,096` (both `2 * moe_intermediate_size` and `hidden_size`).

## Dual-Host 32-Die Mode (2 Hosts x 8 Physical Cards x 2 Dies)

For two 910C hosts (16 physical cards / 32 logical devices), start a single external Ray cluster across both hosts (one head on the primary node, one worker joining the head), then submit once from the head with `NNODES=2`:

```bash
export HF_CHECKPOINT=/path/to/GLM-5.3-Flash-BF16-16L
export DATA_PATH=/path/to/opensearch_vl/32k/train.jsonl
export RELAX_ENTRYPOINT_MODE=external
export MASTER_ADDR="${MASTER_ADDR:?Set MASTER_ADDR to the Ray head node IP}"
# Network interface names are host-specific; set NIC to the inter-node interface on your hosts.
export NIC="${NIC:?Set NIC to your host inter-node interface name}"
export HCCL_SOCKET_IFNAME="$NIC" GLOO_SOCKET_IFNAME="$NIC" TP_SOCKET_IFNAME="$NIC"
NNODES=2 NUM_STEPS=14 bash scripts/training/sft/run-glm5.3-flash-sft-fsdp-turbo-16xnpu.sh
```

- When `NNODES=2` and `TURBO_CONFIG` is unset, the launcher selects `configs/turbo_config/glm5_3_flash/32die.yaml` (`fully_shard_parallel_size=32`, `expert_parallel_size=32`, `expert_fully_shard_parallel_size=1`, `288 / 32 = 9` routed experts per logical die, ~0.72 TiB/host CPU offload footprint for the 16-layer checkpoint).
- Compared to the 16-GPU H800 Megatron alignment baseline (`EP=16`, `TP=4`, `CP=4`), dual-host 910C runs `EP=32` (`data_size=32`, 4 samples per logical die at `GBS=128`) while keeping `--calculate-per-token-loss`, global batch size `128`, seed `42`, and Megatron-aligned AdamW grouping identical.
- As a safety guard, setting `NNODES > 1` without both `RELAX_ENTRYPOINT_MODE` and `MASTER_ADDR` fails fast before `local-npu.sh` so multi-node runs never trigger local process cleanup.
- Set `RELAX_GLM5_SFT_AUDIT=1` only when collecting per-step producer index digests and pre-clip dense/expert gradient norm breakdowns; keep it unset for standard throughput benchmarking.
