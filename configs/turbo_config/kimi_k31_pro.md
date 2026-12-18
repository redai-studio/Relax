# Kimi K3.1 Pro SFT on 910C

Use one 910C host with 16 logical devices and sufficient host RAM for CPU offload. The four-layer model has about 94.45B parameters. FP32 parameters, gradients and two Adam moments alone can take about 1.4 TiB across the host. The reference machine has a 1,900 GiB container limit. Full-depth training needs a separate memory and parallelism plan.

## Prepare the backend

Start from the Torch 2.13 / CANN 9.2 environment in [PR #928](https://github.com/redai-studio/Relax/pull/928). Its default FSDPTurbo revision predates the [Kimi example](https://gitcode.com/Ascend/FSDPTurbo/blob/68754b2259ffab2364120bf496bb11bce37c9866/examples/kimi_k31_pro/config.yaml). Use a separate source checkout for this job. Run the following from the Relax root with a fresh writable checkout path.

```bash
export KIMI_TURBO_ROOT="${PWD}/../FSDPTurbo-kimi-k31"
git clone https://gitcode.com/Ascend/FSDPTurbo.git "$KIMI_TURBO_ROOT"
git -C "$KIMI_TURBO_ROOT" checkout --detach 68754b2259ffab2364120bf496bb11bce37c9866
git -C "$KIMI_TURBO_ROOT" apply "$PWD/docker/npu_patch/fsdp_turbo/kimi_k31_pro.patch"
```

The patch uses the image's FLA package, defers private FSDP imports and runs 96-head DSA as three 32-head groups with shared KV and indices. The recipe uses [PR #991](https://github.com/redai-studio/Relax/pull/991) for fused AdamW and simultaneous token and sample limits. Keep Qwen-specific performance switches disabled.

## Run from the Relax root

Use an indexed four-layer HF checkpoint with its tokenizer and image processor. The loader accepts BF16 weights and routed experts in MXFP4. To create a reduced checkpoint from the original release, run the optional preparation command once with a new output directory. Keep the source shards mounted because the preparation tool creates symlinks.

```bash
# Optional if HF_CHECKPOINT already points to the four-layer model
python3 -m scripts.tools.prepare_kimi_k31_smoke model "$FULL_CHECKPOINT" "$HF_CHECKPOINT" --num-layers 4
```

Set `HF_CHECKPOINT` and `DATA_PATH` to absolute paths visible to all workers. Use OpenSearch-VL JSONL or Parquet rows with `messages`, `images` and optional `tools`. Images must be readable on the host. Keep at least one image per row for the reference run. Text-only and image-bearing ranks cannot enter different sharded vision forwards in the same microbatch.

```bash
export HF_CHECKPOINT DATA_PATH KIMI_TURBO_ROOT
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
