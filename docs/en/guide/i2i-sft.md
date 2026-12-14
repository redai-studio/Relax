# Image-to-Image SFT

Image-edit supervised training uses Relax's standard `train` entrypoint, Controller,
Actor, RayTrainGroup, and FSDP2. A CPU SFT producer writes sample indices to
TransferQueue, and training workers read the images. The head node does not need
the model or raw images mounted. The model directory, metadata, and images must be
accessible to every training worker; the checkpoint output directory must be
shared across workers.

The default SenseNova U1.5 MoT Edit adapter supports full-parameter and LoRA training. Supply the source image first, followed by an optional glyph image. The target image provides supervision and does not count toward the conditioning-image limit. Images retain their aspect ratio and align to the model's patch size within a default budget of 1024² pixels.

The original Qwen-Image-Edit model supports DiT LoRA with one reference image. The adapter does not support Edit-Plus.

## Data

`--prompt-data` points to a JSON array. Image paths are relative to `data_root`,
or can be absolute:

```json
[
  {
    "image": "target/001.png",
    "edit_image": ["source/001.png", "glyph/001.png"],
    "prompt": "替换图片中的文字"
  }
]
```

Without a glyph image, keep only the first `edit_image` entry and set
`CONDITIONING_IMAGES=1`. `DATASET_SIZE` must match the number of metadata rows.
Workers verify that the dataset hash is consistent across all ranks.

## Launch

Use a dedicated Ray cluster. `RELAX_SKIP_CLUSTER_CLEANUP=1` skips cleanup before submission, but the training driver shuts down all Ray Serve applications on exit. The LoRA example requires PyTorch 2.8 or later and a matching torchvision build.

```bash
MODEL_PATH=/shared/models/SenseNova \
DATA_ROOT=/shared/data \
METADATA_PATH=/shared/data/train.json \
DATASET_SIZE=64 \
SAVE_DIR=/shared/runs/i2i-smoke \
MODE=lora CONDITIONING_IMAGES=1 STEPS=5 RAY_NO_WAIT=1 RELAX_SKIP_CLUSTER_CLEANUP=1 \
bash scripts/entrypoint/ray-job.sh scripts/training/diffusion/run-sensenova-i2i-sft-8xgpu.sh
```

For SenseNova full-parameter training with a glyph image, set `MODE=full CONDITIONING_IMAGES=2`. The recipe uses BF16 computation, FP32 gradient reduction and optimizer master weights, and a 200-step linear warmup followed by a constant learning rate. LoRA defaults to rank 32, alpha 32 and a learning rate of 1e-4. Full-parameter text replacement uses 1e-6.

For Qwen-Image-Edit, point `MODEL_PATH` to the local model directory, keep `MODE=lora CONDITIONING_IMAGES=1` and append `--model-adapter-path relax.models.qwen_image.edit_sft.QwenImageEditSFTAdapter` to the command.

## Frozen condition cache

The cache is off by default (`CONDITION_CACHE_BYTES=0`). For repeated prompts and reference images, set `CONDITION_CACHE_BYTES=2147483648` to cache up to 2 GiB of features per GPU rank. `CONDITION_CACHE_ENTRIES` limits the number of entries per rank (default 128).

SenseNova can reuse prefix keys, values and image position IDs when its vision and understanding parameters are frozen. Qwen-Image-Edit reuses prompt embeddings and reference image latents. Training noise and target VAE samples are always drawn anew.

If any FSDP rank misses, all ranks re-encode. Divide `condition_cache/hits` by `condition_cache/lookups` to get the effective hit rate. The cache starts empty on resume.

## Resume and Constraints

Set `LOAD_DIR` to the previous output directory. `STEPS` is the total step count to
reach, not the number of additional steps. Resume loads the latest committed
`i2i_sft/iter_*` checkpoint, including optimizer and scheduler state, per-rank RNG
state, and completed steps. The Controller resets the producer to the Actor's
restored step, so prefetch does not change the resumed sample order. Changes to
the dataset, GPU count, batch size, LoRA settings, or optimizer configuration are
rejected for exact resume.

Each optimizer step consumes one global batch. The microbatch size must be 1,
and the global batch size must be divisible by the GPU count. At the end of each
epoch, samples from the beginning are repeated to fill the final global batch.
This path supports synchronous FSDP data parallelism only. Text packing, text
PPL evaluation or prediction, RL rollout/reward, and TP/PP/CP are not part of it.

The SenseNova adapter includes the native model and preprocessing; it does not
depend on the DiffSynth runtime. Adapted source files retain the upstream copyright
and source attribution in their headers; the Apache-2.0 license is provided in the
repository root `LICENSE`. Model weights and tokenizers are supplied separately
and remain subject to their own licenses.

## Export

Export a committed checkpoint in a separate CPU process:

```bash
python examples/diffusion/export_i2i_sft.py \
  --checkpoint /shared/runs/i2i-smoke/i2i_sft/iter_0000005 \
  --output /shared/exports/adapter.safetensors
```

SenseNova LoRA exports use BF16 weights and parameter names relative to the DiT. Export requires alpha to equal rank. For full-parameter checkpoints, set `--output` to a new directory for the BF16 model shards and tokenizer configuration.

For Qwen-Image-Edit LoRA, set `--output` to a new directory and load the weights with `pipeline.load_lora_weights(directory, weight_name="pytorch_lora_weights.safetensors")` in Diffusers.

Exports do not include optimizer state. Use the original DCP checkpoint to continue training.
