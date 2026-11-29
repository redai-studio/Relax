# Docker Release Guidelines

## Overview

Public image: **`ghcr.io/redai-studio/relaxrl:latest`**.

```bash
docker pull ghcr.io/redai-studio/relaxrl:latest
```

We publish two types of Docker images for Relax:

### 1. Stable Version

- Based on specific SGLang releases
- Patches are stored and maintained for these versions
- Recommended for production use

### 2. Latest Version

- Aligns with `lmsysorg/sglang:latest`
- Contains the most recent features and improvements
- Recommended for development and testing

## Build GPU Images

Run these commands from the repository root. Set `REGISTRY` to your registry and optional namespace; `IMAGE_REPOSITORY` defaults to `relax`.

For CUDA 12, the default base is `ghcr.io/redai-studio/relaxrl:sglang-v0.5.21-cu129`.
See [CUDA-129.md](CUDA-129.md) to build your own base, or set `BASE_IMAGE`
to another compatible SGLang 0.5.21 image.

```bash
export REGISTRY=ghcr.io/redai-studio
export IMAGE_REPOSITORY=relaxrl

# Build and push all four train images.
make docker-train

# Build and push all four dev images, building missing train images first.
make docker-dev

# Build only the Blackwell dev image locally.
DO_PUSH=0 make docker-dev-cu13-blackwell
```

`make train` is an alias for `make docker-train`. Each variant checks its own image tag, so an existing cu12 image does not skip missing cu13 images.

`train` images contain the Dockerfile's `train` stage. `dev` images build the final `relax` stage with the remaining dependencies and patches. `make docker-dev` builds Hopper and Blackwell variants for CUDA 12.9 and 13.0; use the individual targets below to select one.

| Variant             | Dockerfile               | Train target                  | Dev target                  |
| ------------------- | ------------------------ | ----------------------------- | --------------------------- |
| CUDA 12.9 Hopper    | `docker/Dockerfile`      | `docker-train-cu12-hopper`    | `docker-dev-cu12-hopper`    |
| CUDA 12.9 Blackwell | `docker/Dockerfile`      | `docker-train-cu12-blackwell` | `docker-dev-cu12-blackwell` |
| CUDA 13.0 Blackwell | `docker/Dockerfile.cu13` | `docker-train-cu13-blackwell` | `docker-dev-cu13-blackwell` |
| CUDA 13.0 Hopper    | `docker/Dockerfile.cu13` | `docker-train-cu13-hopper`    | `docker-dev-cu13-hopper`    |

The CUDA 12.9 Hopper targets retain the `docker-train-cu12` and `docker-dev-cu12` aliases and the `cu12` tag suffix. Blackwell targets select `GPU_ARCH=blackwell`. `docker/Dockerfile.cu13` replaces the former `docker/Dockerfile_Blackwell`.

> CUDA 13 provides candidate compilation configurations for Hopper and Blackwell. Full image builds and GPU runtime validation, including forward/backward checks, require separate verification. These build targets alone do not establish Blackwell support in the published `latest` image.

### DSpark training images

The four `dev` targets install patched SpecForge 0.2.0 against SGLang 0.5.21, PyTorch 2.13.0 and Transformers 5.16.0. CUDA 12.9 Blackwell recompiles SGLang AOT kernels and DeepEP from the pinned sources for SM100/SM103. The published CUDA 12.9 training-wheel cache is for Hopper. Select a matching train image when overriding the default.

For a local H800 build and a two-step, single-GPU FSDP smoke test using synthetic offline features:

```bash
make docker-dev-cu12-hopper REGISTRY=localhost DO_PUSH=0 DEV_IMAGE=relax:dspark-h800-cu129
docker run --rm --gpus device=0 --shm-size=2g relax:dspark-h800-cu129 python /opt/relax/check_dspark_gpu.py
```

Use the corresponding image on each target GPU. The image build also runs the upstream DSpark-V4 CPU model tests.

### Image Tags and Reuse

Images use `<REGISTRY>/<IMAGE_REPOSITORY>:<tag>`, with these default tags:

| Variant           | Train tag                               | Dev tag                               |
| ----------------- | --------------------------------------- | ------------------------------------- |
| CUDA 12 Hopper    | `train-YYYYMMDD-<hash8>-cu12`           | `dev-YYYYMMDD-<hash8>-cu12`           |
| CUDA 12 Blackwell | `train-YYYYMMDD-<hash8>-cu12-blackwell` | `dev-YYYYMMDD-<hash8>-cu12-blackwell` |
| CUDA 13 Blackwell | `train-YYYYMMDD-<hash8>-cu13-blackwell` | `dev-YYYYMMDD-<hash8>-cu13-blackwell` |
| CUDA 13 Hopper    | `train-YYYYMMDD-<hash8>-cu13-hopper`    | `dev-YYYYMMDD-<hash8>-cu13-hopper`    |

The date is the build date and `hash8` is the first eight characters of the current Git commit. `DO_PUSH=1` is the default: existing remote images are skipped, and new images are pushed. With `DO_PUSH=0`, existing local images are skipped and nothing is pushed. `REGISTRY` is required in both modes because it forms part of the image name.

### Base and Train Image Overrides

The Makefile reads these variables from the environment or from command-line assignments such as `make docker-dev CU13_BASE_IMAGE=...`:

| Variant           | Base image override | Train image override         |
| ----------------- | ------------------- | ---------------------------- |
| CUDA 12 Hopper    | `BASE_IMAGE`        | `TRAIN_IMAGE`                |
| CUDA 12 Blackwell | `BASE_IMAGE`        | `CU12_BLACKWELL_TRAIN_IMAGE` |
| CUDA 13 Blackwell | `CU13_BASE_IMAGE`   | `CU13_BLACKWELL_TRAIN_IMAGE` |
| CUDA 13 Hopper    | `CU13_BASE_IMAGE`   | `CU13_HOPPER_TRAIN_IMAGE`    |

When a base override is unset, the corresponding Dockerfile selects its pinned base. `CU13_BASE_IMAGE` applies to both CUDA 13 variants independently of `BASE_IMAGE`. Each variant has a separate train image because its CUDA kernels target different architectures; there is no shared `CU13_TRAIN_IMAGE` variable.

For dev builds, a nonempty train override is used directly without building the train stage. Without an override, the matching default train tag is checked and built if missing. For train targets, the same variable selects the output image tag.

`CU12_BLACKWELL_DEV_IMAGE` overrides the CUDA 12.9 Blackwell dev tag. `DEV_IMAGE` can override the CUDA 12 Hopper dev output tag through a Make command-line assignment. For CUDA 13, set `CU13_BLACKWELL_DEV_IMAGE` or `CU13_HOPPER_DEV_IMAGE` in the environment or on the Make command line; command-line values take precedence. An unset, empty, or whitespace-only CUDA 13 dev override keeps that variant's default tag. Each override applies only to its own variant, including when using `make docker-dev`, and does not change which train image is used.

```bash
# Reuse an existing Blackwell train image; replace the date/hash placeholders.
CU13_BLACKWELL_TRAIN_IMAGE="$REGISTRY/$IMAGE_REPOSITORY:train-YYYYMMDD-HASH8-cu13-blackwell" \
  DO_PUSH=0 make docker-dev-cu13-blackwell
```

See the [English installation guide](../docs/en/guide/installation.md) or [中文安装指南](../docs/zh/guide/installation.md) for container setup and direct Docker build examples.

CUDA 12.9 / Hopper 的 SGLang 构建、训练 wheel 缓存导出与复用，见 [CUDA-129.md](CUDA-129.md)。

### CUDA Patches and MoK

CUDA and ROCm builds use `patch/latest/megatron.patch`, a symlink to
`patch/megatron/20260915-4a4de8657.patch`. This versioned file contains the complete
Bridge/MCore changes, with `common`, `cu13`, and `blackwell` sections selected in
order. ROCm retains its existing Kimi/checkpoint fixes by applying `common` and
`cu13`; the section name does not install CUDA dependencies. Keep new Megatron
changes in this file rather than adding feature patches. Historical versioned
Megatron and SGLang patches remain available.

`PATCH_VERSION` defaults to `latest` and continues to select
`patch/${PATCH_VERSION}/megatron.patch`. Custom patch sets must supply the
complete merged patch with the same sections. CUDA 12 selects the complete
SGLang v0.5.21 patch through `patch/${PATCH_VERSION}/sglang.patch` for both
the Rust tree core and the runtime. With `ENABLE_SGLANG_PATCH=0`, it applies
only the package metadata needed for Transformers compatibility and uses the
binding from the base image. CUDA 13 uses the same versioned SGLang patch.
Third-party patches remain
standalone files, grouped by component and version; build helpers remain under
`scripts/`.

The CUDA 13 Blackwell final image also builds and installs MoK for SM103.
There is no separate MoK Dockerfile. See [MoK usage and limitations](mok/README.md).
Hopper and CUDA 12 retain their existing backend selection.

## Build the ROCm Image

`docker/Dockerfile.rocm` targets AMD Instinct GPUs; `GPU_ARCH` selects the variant:

| `GPU_ARCH`         | GPUs           | SGLang base image                      |
| ------------------ | -------------- | -------------------------------------- |
| `gfx950` (default) | MI350X, MI355X | `lmsysorg/sglang:v0.5.21-rocm10-mi35x` |
| `gfx942`           | MI300X, MI325X | `lmsysorg/sglang:v0.5.21-rocm10-mi30x` |

```bash
docker build -f docker/Dockerfile.rocm -t relax:dev-rocm-gfx950 .
docker build -f docker/Dockerfile.rocm --build-arg GPU_ARCH=gfx942 -t relax:dev-rocm-gfx942 .
```

See the [English ROCm guide](../docs/en/guide/rocm.md) or [中文 ROCm 指南](../docs/zh/guide/rocm.md) for running containers and training.

## Pre-Release Testing

Before each update, we perform comprehensive testing on the following models using Hopper GPUs:

| Model              | Sync | Async |
| ------------------ | ---- | ----- |
| Qwen3-4B           | ✓    | ✓     |
| Qwen3-30B-A3B      | ✓    | ✓     |
| Qwen3-omni-30B-A3B | ✓    | ✓     |
| Qwen3.5-35B-A3B    | ✓    | ✓     |

## Testing Modes

- **Sync**: Synchronous training mode
- **Async**: Asynchronous training mode

All models are tested in both modes to ensure stability and compatibility across different training scenarios.
