# AMD ROCm

Relax runs on AMD Instinct GPUs through a ROCm Docker image built from `docker/Dockerfile.rocm`. The training scripts, launchers, and configuration are the same as on NVIDIA GPUs; the image supplies a ROCm build of the software stack underneath them:

- **Base**: `rocm/primus:v26.11` (ROCm 10.3 SDK, PyTorch 2.15 for ROCm, Transformer Engine, flash-attn and aiter kernels for both GPU generations), pinned by digest.
- **SGLang v1.0.0** built from source with the same Relax patch, Rust radix-tree cache, and DP-aware router as the CUDA 13 image, plus the ROCm fixes in `docker/patch/rocm/`.
- **Megatron** built from the same Megatron-Bridge and Megatron-Core commits and patch as the CUDA 13 image.

## Supported GPUs

The `GPU_ARCH` build argument selects the GPU generation. Both values use the same base image.

| `GPU_ARCH` | GPUs | Notes |
| --- | --- | --- |
| `gfx950` (default) | MI350X, MI355X | |
| `gfx942` | MI300X, MI308X | Also rebuilds ROCr with the VMM IPC import fix from rocm-systems `6d77f814a5`, which first ships in ROCm 10.4. Without it, colocated rollout weights are corrupted on GPUs other than GPU 0. |

Both targets come from the same Dockerfile and were validated with Qwen3-30B-A3B smoke runs in colocate and fully async mode, on MI350X and MI308X.

## Build the Image

Run the build from the repository root. The build does not need a GPU, but it downloads sources and packages from GitHub, PyPI, and the Rust toolchain servers, and the resulting image is about 36 GB.

```bash
cd Relax

# MI350X / MI355X
DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile.rocm -t relax:dev-rocm-gfx950 .

# MI300X / MI308X
DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile.rocm --build-arg GPU_ARCH=gfx942 -t relax:dev-rocm-gfx942 .
```

Docker's standard proxy arguments (`--build-arg HTTP_PROXY=...`, `HTTPS_PROXY`, `NO_PROXY`) apply when the build host needs a proxy.

## Start a Container

Mount the repository and your model and data directories, and pass the ROCm devices into the container:

```bash
docker run -it --init \
  --device /dev/kfd --device /dev/dri \
  --group-add video --group-add render \
  --ipc host --network host \
  --security-opt seccomp=unconfined \
  -v "$(pwd):/root/Relax" \
  -v /path/to/models_and_data:/root/exp \
  relax:dev-rocm-gfx950 /bin/bash
```

`/dev/kfd` and `/dev/dri`, together with the `video` and `render` groups, give the container access to the AMD GPUs; the ROCm equivalent of `--gpus all`. `--ipc host` provides the shared memory that PyTorch and colocated training use between processes, and `--network host` lets Ray and the SGLang engines use the host's network directly. `--init` runs a small init process that reaps exited Ray workers, which otherwise accumulate as defunct processes during long jobs.

Examples that run agent tools inside Apptainer sandboxes, such as [Mini-SWE-Agent](https://github.com/redai-studio/Relax/tree/main/examples/mini_swe_agent), also need `--privileged` so that Apptainer can mount its images.

Inside the container, confirm that PyTorch sees the GPUs:

```bash
rocm-smi
python -c "import torch; print(torch.cuda.device_count(), torch.version.hip)"
```

PyTorch for ROCm keeps the `torch.cuda` API, so the first number is the GPU count and the second is the HIP version.

## Run Training

Launch training with the same scripts and environment variables as in the [Quick Start](./quick-start.md). For example, with the Qwen3-4B model and DAPO-Math data under `/root/exp`:

```bash
cd /root/Relax
export EXP_DIR=/root/exp
bash scripts/training/text/run-qwen3-4B-8xgpu.sh
```

The image already contains the patched Megatron tree at `/root/Megatron-LM`, which is the default `MEGATRON` path in `scripts/entrypoint/local.sh`, so no extra path setup is needed. The local launcher assumes 8 GPUs unless `NUM_GPUS` is set.

## ROCm Runtime Settings

The image sets these environment variables. Keep them unless you are debugging the behavior they control:

| Variable | Value | Purpose |
| --- | --- | --- |
| `SGLANG_USE_AITER` | `1` | Uses aiter's MoE, attention and norm kernels, as SGLang's own ROCm images do. |
| `RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO` | `0` | Keeps GPUs visible to Ray actors that request no GPUs, so device checks in those actors do not fail. |
| `SGLANG_RUST_BUILD_MODE` | `never` | Uses the Rust radix-tree cache built into the image instead of compiling one in every new container. |

aiter's fused MoE runs only when each GPU's share of the expert intermediate size is a multiple of 128; otherwise SGLang logs `aiter CK fused-MoE does not support this layer` and falls back to the Triton MoE kernel.
