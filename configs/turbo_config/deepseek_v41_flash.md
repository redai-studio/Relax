# DeepSeek V4.1 Flash SFT on 910C

Use the same 910C Turbo image on all 16 Ray hosts in one supernode. Each host exposes eight physical cards as 16 logical NPUs. The [Dockerfile](../../docker/Dockerfile.npu_turbo) installs CANN 9.3.0-beta.2 and [FSDPTurbo `64a85795`](https://gitcode.com/Ascend/FSDPTurbo/commit/64a857956aec27cb1d52e2316b2bfbe2a3ff086f) with the [training patch](../../docker/npu_patch/fsdp_turbo/fsdpturbo.patch).

Build the image from this revision. The [HyperMulticore patch](../../docker/npu_patch/fsdp_turbo/fused_ops/hyper-multicore.patch) leaves mHC tiling registration to CANN. An older wheel can register the same functions twice and produce non-finite values, even on the same CANN version.

Use the matching Relax checkout at `/root/Relax` on every host. Mount it there if the image does not include Relax. Mounting the checkout alone does not update the installed wheels.

Mount the composite BF16 checkpoint and the OpenSearch-VL SFT file at the same absolute paths on every host. The checkpoint includes the original configuration, indexed safetensors, vision weights, Engram tables, tokenizer and native encoding files. Each JSONL record contains `messages`, `images` and optional `tools`.

Run the [training script](../../scripts/training/sft/run-deepseek-v4.1-flash-sft-fsdp-turbo-256xnpu.sh) once on the Ray head. Set the checkpoint directory, JSONL path and inter-host network interface for your cluster.

```bash
cd /root/Relax
MODEL_DIR=/path/to/checkpoint DATA_PATH=/path/to/train.jsonl \
GLOO_SOCKET_IFNAME="${TRAIN_INTERFACE:?Set TRAIN_INTERFACE}" RAY_JOBS_ADDRESS=http://127.0.0.1:8265 \
bash scripts/training/sft/run-deepseek-v4.1-flash-sft-fsdp-turbo-256xnpu.sh
```

The [recipe](deepseek_v41_flash.yaml) runs 50 updates with GBS 512, KV CP 4, FSDP 64 and EP 32. Relax sorts each global batch by length and distributes eight samples to each of 64 data groups. Training skips samples that exceed 32,768 tokens after multimodal expansion. KV CP 4 supports training only. Evaluation requires KV CP 1. A microbatch holds up to four samples and 36,864 tokens after padding, or 9,216 tokens per rank with KV CP 4. Data groups can use different sample counts per microbatch while keeping the same number of forward and backward passes. Relax runs manual garbage collection every four updates. All 40 layers use recomputation. AscendC handles compression, sparse MLA and mHC premix. The two Indexers and partial RoPE use eager execution. The optimizer is fused AdamW with zero weight decay. The vision tower, aligner, image markers, router, Indexer and host Engram table stay frozen. MTP and checkpoint writes are off.

Use `DRY_RUN=1` to inspect the command or `NUM_STEPS=8` for a short run. For throughput in token/s/card, divide the sum of `perf/actor_train_tokens` by the sum of `perf/actor_train_time` and by 128 physical cards, excluding the first update. Compare loss and pre-clipping gradient norm on the same batches from step one.
