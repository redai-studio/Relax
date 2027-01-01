# DeepSeek V4.1 Flash SFT on 910C

Use the same [910C image](../../docker/Dockerfile.npu) on all 16 Ray hosts in one supernode. Each host exposes eight physical cards as 16 logical NPUs.

Build the image from this revision. The pinned [HyperMulticore revision](https://github.com/mindspore-ai/hyper-multicore/commit/2ebbd58db1bdfc57012664342e118b24ad0ea082) leaves mHC tiling registration to CANN. An older wheel can register the same functions twice and produce non-finite values.

Use the matching Relax checkout at `/root/Relax` on every host. Mount it there if the image does not include Relax. Mounting the checkout alone does not update the installed wheels.

Mount the composite BF16 checkpoint and the OpenSearch-VL SFT file at the same absolute paths on every host. The checkpoint includes the original configuration, indexed safetensors, vision weights, Engram tables, tokenizer and native encoding files. Each JSONL record contains `messages`, `images` and optional `tools`.

Run the [training script](../../scripts/training/sft/run-deepseek-v4.1-flash-sft-fsdp-turbo-256xnpu.sh) once on the Ray head. Set the checkpoint directory, JSONL path and inter-host network interface for your cluster.

```bash
cd /root/Relax
MODEL_DIR=/path/to/checkpoint DATA_PATH=/path/to/train.jsonl \
GLOO_SOCKET_IFNAME="${TRAIN_INTERFACE:?Set TRAIN_INTERFACE}" RAY_JOBS_ADDRESS=http://127.0.0.1:8265 \
bash scripts/training/sft/run-deepseek-v4.1-flash-sft-fsdp-turbo-256xnpu.sh
```

The [recipe](deepseek_v41_flash.yaml) runs 50 updates with GBS 512, KV CP 4, FSDP 64 and EP 32. Relax sorts each global batch by length and distributes eight samples to each of 64 data groups. Training skips samples that exceed 32,768 tokens after multimodal expansion. A microbatch holds up to four samples and 36,864 tokens after padding, or 9,216 tokens per rank with KV CP 4. Data groups can use different sample counts per microbatch while keeping the same number of forward and backward passes. Relax runs manual garbage collection every four updates. All 40 layers use recomputation. AscendC handles compression, sparse MLA and mHC premix. The two Indexers and partial RoPE use eager execution. The optimizer is fused AdamW with zero weight decay. The vision tower, aligner, image markers, router, Indexer and host Engram table stay frozen. MTP and checkpoint writes are off.

KV CP 4 supports training only. For evaluation, copy the YAML file, set `distributed.kv_allgather_parallel_size: 1` and `ops.sparse_flash_mla: eager`, and pass the copy via `TURBO_CONFIG`. With KV CP 1, the fused kernel cannot apply the mask for right-padded sequences.

Use `DRY_RUN=1` to inspect the command or `NUM_STEPS=8` for a short run. Read per-card training throughput from `perf/actor_train_tok_per_s_per_card`. For a multi-step average, exclude the first update and divide total input tokens by total Actor training time and 128 physical cards. `perf/mfu/actor_train` uses the per-die BF16 peak and all 256 logical devices. Compare loss and pre-clipping gradient norm on the same batches from step one.
