# Kimi K3.1 Pro SFT and GRPO on 910C

The [Kimi K3.1 Pro configuration](kimi_k31_pro.yaml) trains all 93 layers on 64 hosts with eight physical 910C devices per host. Each device exposes two logical NPUs, giving 1,024 training ranks on 512 devices.

## Prepare the backend

Before running either setup path, use a Relax checkout that includes [PR #1114](https://github.com/redai-studio/Relax/pull/1114). It provides the Kimi Docker build option and `docker/npu_patch/fsdp_turbo/kimi_k31_pro.patch`. Until it lands, use the [PR #1114 source tree](https://github.com/Michael-Salon/Relax/tree/2f16f16e444bfae9b0cf85f4304814b7a1830e6c) for the setup commands below. Run training from the Relax checkout with Kimi SFT support.

If your SGLang build leaves `sglang_attn_dp_size` unset, include [PR #1113](https://github.com/redai-studio/Relax/pull/1113) in the training checkout to handle that default during argument parsing.

Build the Kimi variant of the [Torch 2.13 / CANN 9.2 image](../../docker/Dockerfile.npu_turbo). It sets `FSDPTURBO_ROOT` to the patched installation. The default build keeps the Qwen revision.

```bash
docker build -f docker/Dockerfile.npu_turbo --build-arg FSDPTURBO_VARIANT=kimi-k31 -t relax-turbo:kimi-k31 .
```

For development on an existing CANN 9.2 image, set `KIMI_TURBO_ROOT` to override the image checkout. Run the following from the Relax root with a fresh writable checkout path.

```bash
export KIMI_TURBO_ROOT="${PWD}/../FSDPTurbo-kimi-k31"
git clone https://gitcode.com/Ascend/FSDPTurbo.git "$KIMI_TURBO_ROOT"
git -C "$KIMI_TURBO_ROOT" checkout --detach 68754b2259ffab2364120bf496bb11bce37c9866
git -C "$KIMI_TURBO_ROOT" apply "$PWD/docker/npu_patch/fsdp_turbo/kimi_k31_pro.patch"
```

The patch uses the image's FLA package, defers private FSDP imports and runs 96-head DSA as three 32-head groups with shared KV and indices. The recipe uses [PR #991](https://github.com/redai-studio/Relax/pull/991) for fused AdamW and simultaneous token and sample limits. Keep Qwen-specific performance switches disabled.

## Full-depth SFT on 64 hosts

Run the [512-card launcher](../../scripts/training/sft/run-kimi-k3.1-pro-sft-fsdp-turbo-512xnpu.sh) once on the Ray head. Initialize CANN on every host before starting Ray. Check that Python can import `cann_ops_transformer` and `cann_ops_nn`. Configure the HCCL and Gloo network interfaces for the cluster.

Set `MASTER_ADDR` to the Ray head IP. Mount the source trees, checkpoint and data at identical absolute paths on all workers.

- Set `HF_CHECKPOINT` to the indexed 93-layer Hugging Face checkpoint directory with its tokenizer and image processor. The loader accepts BF16 weights and MXFP4 routed experts.
- Set `DATA_PATH` to an OpenSearch-VL JSONL or Parquet file with `messages`, `images` and optional `tools`. Use at least one readable image per sample to keep the sharded vision forwards aligned across ranks.

The default invocation submits to an existing Ray cluster. It never starts or stops Ray.

```bash
export MASTER_ADDR HF_CHECKPOINT DATA_PATH
script=scripts/training/sft/run-kimi-k3.1-pro-sft-fsdp-turbo-512xnpu.sh
DRY_RUN=1 bash "$script"
bash "$script"  # Eight updates by default
```

On **dedicated hosts only**, run the command below on each host to use the [multi-node NPU entrypoint](../../scripts/entrypoint/local-npu-multinode.sh). It stops local Ray and Python processes before startup. Set `MASTER_ADDR` to the head pod name and provide each host's own `POD_NAME` and `HOST_IP`. Leave `RELAX_ENTRYPOINT_MODE`, `RAY_ADDRESS` and `RAY_DASHBOARD_ADDRESS` unset. Workers join the cluster and only the head submits training.

```bash
START_LOCAL_RAY=1 WORLD_SIZE=64 NUM_NPUS=16 bash "$script"
```

The full-depth recipe uses pretrained weights and learned routing. It freezes the vision tower and DSA indexer, preserves the thinking template and computes a global mean over supervised tokens. `NUM_STEPS` sets the number of updates to attempt. The 1,000-step cosine schedule is independent of the test length. This recipe does not request checkpoint export.

| Setting           | Full-depth recipe                                                       |
| ----------------- | ----------------------------------------------------------------------- |
| Batch             | Global 256, microbatch 1, dynamic sequences up to 32,768 tokens         |
| Dense parallelism | FSDP 1,024, Ulysses CP 4, TP 1, effective DP 256                        |
| Experts           | EP 64, Expert FSDP 16, expert input shards placed on adjacent ranks     |
| Precision         | FP32 master parameters and reductions, BF16 compute                     |
| Optimizer         | AdamWSwap with a 30% device residency budget for optimizer states       |
| Activations       | 8 GiB swap cache with a 1 GiB soft retention limit (`keep_rate: 0.125`) |
| Recomputation     | Language layers only, with KDA recomputation skipped                    |
| FSDP prefetch     | One module ahead in each direction, zero expert layers offloaded        |

The language model shards the expanded multimodal sequence after image encoding. Targets shift before sharding, so a boundary prediction can supervise the following rank's first token. Router replay keeps detached top-k and gather outputs on the device until recomputation consumes them. Keep `memory.chunk_loss` disabled.

`relax_performance.kimi_pairwise_fsdp` splits dense world collectives into two stages on a 512 × 2 mesh. It requires adjacent ranks on the same physical device and native FSDP with an even, full-world shard group. Smaller expert groups retain their native collectives. `distributed.expert_fsdp_local` controls the independent expert mesh layout. Both options default to false.

For lower device memory use, set `relax_performance.kimi_offload_expert_layers` to the number of trailing MoE layers to place on the host. This requires native Expert FSDP, AdamWSwap and `cpu_offload: false`.

### Reproduce the 100-step run

The 100-step experiment also used a window of four pending optimizer writeback batches. Apply the [optional AdamWSwap patch from PR #1096](https://github.com/redai-studio/Relax/pull/1096) to the same FSDPTurbo checkout. The full-depth script forwards the window to the training actors.

```bash
FSDP_TURBO_D2H_WINDOW=4 NUM_STEPS=100 DRY_RUN=1 bash "$script"
FSDP_TURBO_D2H_WINDOW=4 NUM_STEPS=100 bash "$script"
```

Without the optional patch, leave `FSDP_TURBO_D2H_WINDOW` unset. The unbounded copy schedule can use more reserved memory. Check allocation retries before extending the run.

## Four-layer multimodal GRPO on two hosts

The [GRPO launcher](../../scripts/training/multimodal/run-kimi-k3.1-pro-openr1mm-16x910c.sh) and [smoke configuration](kimi_k31_pro_rl_smoke.yaml) use 16 physical 910C cards, 32 logical NPUs and two colocated TP16 policy engines. Keep EP16 on each host with `expert_fsdp_local: false` and Expert FSDP across both hosts. This keeps each rank responsible for 56 of 896 experts. Materializing a complete BF16 gate/up tensor would require an additional 36.75 GiB per rank.

Use the Kimi FSDPTurbo setup above with the AdamWSwap support from [PR #1096](https://github.com/redai-studio/Relax/pull/1096). For rollout, apply the dedicated [SGLang patch](../../docker/npu_patch/fsdp_turbo/sglang-k31-bd0c28e1.patch) to a clean SGLang checkout at [bd0c28e1](https://github.com/sgl-project/sglang/commit/bd0c28e1c4b79e5e45f2fb747be06c9be17840c8). This patch replaces the image's default SGLang patch for this checkout. Make the patched package and its dependencies available on both hosts before starting Ray.

Prepare a four-layer checkpoint with a matching KDA/DSA layout and the original tokenizer, vision processor, weight index and shards. Use an independent copy of the configuration for BF16 serving. If the source experts are MXFP4, remove `quantization_config` from that copy at both the top level and under `text_config`. FSDPTurbo reads packed experts from the index. SGLang initializes dummy weights and receives BF16 weights online. Keep the original checkpoint unchanged. This directory cannot serve as a standalone BF16 checkpoint.

Start a Ray cluster with 16 logical NPUs per host. Set `HF_CHECKPOINT` to the four-layer directory, `DATA_PATH` to OpenR1MM Parquet with `prompt`, `label` and `image` columns, and `FSDPTURBO_ADMIN_KEY_FILE` to a protected file available at the same path on each host. Run from the Relax root on the head node with CANN initialized and the cluster network interfaces configured.

```bash
export RELAX_ENTRYPOINT_MODE=ray
export RAY_ADDRESS=http://127.0.0.1:8265
export WORKING_DIR="$PWD"
bash scripts/training/multimodal/run-kimi-k3.1-pro-openr1mm-16x910c.sh
```

The default run uses three steps, eight prompts per step and four responses per prompt, with limits of 2,048 prompt and 256 response tokens. Check the rollout reward distribution, truncation rate, log-probability agreement, gradient norm and subsequent weight updates. If every group receives a constant reward, GRPO produces zero advantages. A successful run with zero gradients verifies execution only. Full-depth GRPO and quantized online serving remain unvalidated.
