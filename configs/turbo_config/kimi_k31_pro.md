# Kimi K3.1 Pro SFT on 910C

Choose the four-layer example on one 910C host or the [full-depth recipe](#full-depth-sft-on-64-hosts) on 64 hosts. The four-layer example uses 16 logical devices and CPU offload. The four-layer model has about 94.45B parameters. FP32 parameters, gradients and two Adam moments alone can take about 1.4 TiB across the host. The reference machine has a 1,900 GiB container limit.

## Prepare the backend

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

## Four-layer SFT on one host

Use an indexed four-layer HF checkpoint with its tokenizer and image processor. The loader accepts BF16 weights and routed experts in MXFP4. To create a reduced checkpoint from the original release, run the optional preparation command once with a new output directory. Keep the source shards mounted because the preparation tool creates symlinks.

```bash
# Optional if HF_CHECKPOINT already points to the four-layer model
python3 -m scripts.tools.prepare_kimi_k31_smoke model "$FULL_CHECKPOINT" "$HF_CHECKPOINT" --num-layers 4
```

Set `HF_CHECKPOINT` and `DATA_PATH` to absolute paths visible to all workers. Use OpenSearch-VL JSONL or Parquet rows with `messages`, `images` and optional `tools`. Images must be readable on the host. Keep at least one image per row for the reference run. Text-only and image-bearing ranks cannot enter different sharded vision forwards in the same microbatch.

```bash
export HF_CHECKPOINT DATA_PATH
script=scripts/training/sft/run-kimi-k3.1-pro-sft-fsdp-turbo-16xnpu.sh
DRY_RUN=1 bash "$script"
# Only on a dedicated host. The local NPU entrypoint cleans up existing processes.
bash "$script"
```

The defaults are GBS 16, one sample per microbatch, 32,768 tokens, FSDP 16, EP 16 and TP/CP 1. The vision tower and DSA indexer are frozen. `NUM_STEPS` defaults to 100 with a one-epoch cap. The YAML sets the cosine decay period to 1,000 optimizer updates. Relax computes token-mean loss using the original expanded sequence, with the LM head applied only to supervised prediction positions.

## Expert FSDP

To test Expert FSDP on 16 logical devices, copy the YAML, change the following entries under `distributed` and set `TURBO_CONFIG` to the new file. Keep the other settings unchanged.

```yaml
expert_parallel_size: 8
expert_fully_shard_parallel_size: 2
expert_data_parallel_size: 1
```

EP partitions the 896 experts. Expert FSDP partitions each local projection along its input dimension. Use EP greater than one with Expert FSDP, and choose an Expert FSDP size that divides both 3,584 and 3,072. The loader reads local BF16 columns or the intersecting MXFP4 blocks and scales. EP 8 × Expert FSDP 2 keeps the same number of persistent expert weights per rank as EP 16 × Expert FSDP 1. The all-gather can increase peak device memory.

## Full-depth SFT on 64 hosts

The [full-depth configuration](kimi_k31_pro_1024xnpu.yaml) uses 64 hosts with eight physical 910C devices per host. Each device exposes two logical NPUs. Launch the [1024-rank script](../../scripts/training/sft/run-kimi-k3.1-pro-sft-fsdp-turbo-1024xnpu.sh) once on the head of an idle Ray cluster. Use a Torch 2.13 NPU environment with CANN 9.2 and the patched FSDPTurbo source above. Mount both source trees, the original indexed 93-layer checkpoint and the dataset under identical absolute paths on every node. Initialize the CANN environment on every host before starting Ray. Check that the Python environment can import `cann_ops_transformer` and `cann_ops_nn`. Configure the HCCL and Gloo network interfaces for the cluster.

Set `MASTER_ADDR` to the Ray head IP, `HF_CHECKPOINT` to the full checkpoint directory and `DATA_PATH` to the multimodal training file. Retain the image alignment and dataset requirements of the four-layer recipe. The default invocation submits to an existing Ray cluster. It never starts or stops Ray.

```bash
script=scripts/training/sft/run-kimi-k3.1-pro-sft-fsdp-turbo-1024xnpu.sh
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
