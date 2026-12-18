# Running Relax without Docker

::: warning
`docker/Dockerfile` is the source of truth for every version, commit and patch in the Relax training stack. It moves often, so this note does not restate those pins. If anything below disagrees with the Dockerfile in your checkout, follow the Dockerfile.
:::

Relax's recommended path is the published image. This page is for hosts that cannot run containers — shared servers and HPC nodes where the docker daemon cannot start or apptainer cannot mount a sif/sandbox (see #119).

## Build from the Dockerfile, not from a second copy

The Dockerfile stages (`base`, `sglang`, `train`, `hybridep_builder`, `router_builder`, `tree_core_builder`, `transferqueue_builder`, `relax`) build native CUDA extensions, apply the repository patches, and pin the SGLang, Megatron-Bridge and HybridEP commits. On a bare-metal host, work through those stages in order in your own environment. Keep a checkout of this repository next to the host setup so the patch files under `docker/patch/` and the build scripts under `docker/scripts/` stay reachable.

These stages do not build the native SGLang kernels (`sglang-kernel`, flashinfer, humming-kernels, `sgl-deep-gemm`/`sgl-deep-ep`, `tokenspeed_mla`); they ship prebuilt in the base image and are not reproducible by hand from this repository. **Matching kernels for your torch/CUDA combination are a prerequisite.** Without them the engine stops at `sgl_kernel` import, so this page alone cannot take a clean host to a running Qwen3. Extracting the image layers with skopeo and umoci on another machine is the closest thing to a supported environment, and the practical way to obtain the set.

## Where a host build differs from the image

These are the points the Dockerfile assumes inside the image but you have to adjust outside it:

- **Use a user-writable prefix.** The image stages write to `/root`, `/opt`, `/etc` and `/sgl-workspace` as root. On a shared node, keep sources, wheels, the legacy FLA tree and state records under a directory you own, such as `$HOME/relax`. Only the apt system packages need admin; ask an administrator to preinstall them. The `/etc` provenance copies in the Dockerfile are image bookkeeping, not required to run training — keep their equivalents under the `state` subdirectory of that prefix.

- **Let the torch wheel resolve cuDNN.** The Dockerfile's `nvidia-cudnn-cu12==9.20.0.48` override sits on top of the NGC base torch build. If you start from the official cu129 torch 2.9.0 wheel, let pip resolve cuDNN from that wheel's own metadata (`9.10.2.21`); do not force the 9.20.0.48 override there, or `pip check` reports two disagreeing cuDNN records.

- **Install the SGLang HTTP server's pure-Python runtime deps.** The pinned SGLang commit is installed with `--no-deps` because its own `python/pyproject.toml` targets torch 2.13 / CUDA 13; removing `--no-deps` would replace this cu129 stack with an incompatible one. The HTTP server imports `uvloop` at startup, and neither Relax's requirements nor the `--no-deps` install pulls it, so install `uvloop` explicitly. If another pure-Python import fails at engine startup, take the matching entry from the SGLang commit's `dependencies`; skip entries tied to CUDA 13 or torch 2.13.

- **HybridEP is optional.** Build its wheel only if you run hybrid expert parallelism. The final runtime validator skips the HybridEP check when the wheel is absent; if you do install it, export `RELAX_HYBRID_EP_COMMIT` to the pinned commit before running any check.

## Before a real run

An import sweep is not proof that training works. Bring up the SGLang HTTP engine on the host, then run Qwen3-0.6B for a handful of steps before queueing a real job. Ray startup, SGLang engine bring-up, NCCL and the Megatron loop each fail in their own way.

`docker/scripts/validate_final_runtime.py` is image-only: it reads its manifest from `/etc/relax-fla042-runtime.json` and writes `/etc/relax-final-runtime.json`, which a normal user cannot do on a shared host. Skip it on bare metal and treat the checks above as the host validation.

If a low-cost one-step bare-metal setup (install script or conda environment) emerges later, it can be documented here; until then, the Dockerfile remains the authoritative reference.
