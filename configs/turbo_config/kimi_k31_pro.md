# Kimi K3.1 Pro SFT on 910C

The [Kimi K3.1 Pro configuration](kimi_k31_pro.yaml) trains all 93 layers on 64 hosts with eight physical 910C devices per host. Each device exposes two logical NPUs, giving 1,024 training ranks on 512 devices.

## Prepare the backend

Before running either setup path, use a Relax checkout that includes [PR #1114](https://github.com/redai-studio/Relax/pull/1114). It provides the Kimi Docker build option and `docker/npu_patch/fsdp_turbo/kimi_k31_pro.patch`. Until it lands, use the [PR #1114 source tree](https://github.com/Michael-Salon/Relax/tree/2f16f16e444bfae9b0cf85f4304814b7a1830e6c) for the setup commands below. Run training from the Relax checkout with Kimi SFT support.

If your SGLang build leaves `sglang_attn_dp_size` unset, include [PR #1113](https://github.com/redai-studio/Relax/pull/1113) in the training checkout to handle that default during argument parsing.

Run this build in the PR #1114 checkout. Its [Torch 2.13 / CANN 9.2 Dockerfile](https://github.com/Michael-Salon/Relax/blob/2f16f16e444bfae9b0cf85f4304814b7a1830e6c/docker/Dockerfile.npu_turbo) provides the Kimi variant. It sets `FSDPTURBO_ROOT` to the patched installation. The default build keeps the Qwen revision.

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

The patch uses the image's FLA package, defers private FSDP imports and runs 96-head DSA as three 32-head groups with shared KV and indices. The recipe uses [PR #991](https://github.com/redai-studio/Relax/pull/991) for simultaneous token and sample limits. FSDPTurbo’s configured AdamWSwap factory selects the optimizer kernel. Keep Qwen-specific performance switches disabled.

## Full-depth SFT on 64 hosts

Run the [512-card launcher](../../scripts/training/sft/run-kimi-k3.1-pro-sft-fsdp-turbo-512xnpu.sh) once on the Ray head. Initialize CANN on every host before starting Ray. Check that Python can import `cann_ops_transformer` and `cann_ops_nn`. Configure the HCCL and Gloo network interfaces for the cluster.

Set `MASTER_ADDR` to the Ray head IP. Mount the source trees, checkpoint and data at identical absolute paths on all workers.

- Set `HF_CHECKPOINT` to the indexed 93-layer Hugging Face checkpoint directory with its tokenizer and image processor. The loader accepts BF16 weights and MXFP4 routed experts.
- Set `DATA_PATH` to an OpenSearch-VL JSONL or Parquet file with `messages`, `images` and optional `tools`. Use at least one readable image per sample to keep the sharded vision forwards aligned across ranks.

The default invocation submits to an existing Ray cluster. It never starts or stops Ray. The launcher also saves the submission output in `LOG_DIR` (default `log/` under the Relax root).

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
