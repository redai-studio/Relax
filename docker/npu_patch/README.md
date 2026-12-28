# NPU patches (26.2.0 / core_r0.18.0)

Target versions and commit pins are the `ARG *_COMMIT` values in `Dockerfile.npu`.

| Patch                              | Target repository                         | Applied at image build                                                                                                                                                                                                                                  |
| ---------------------------------- | ----------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `megatron.patch`                   | Megatron-LM core_v0.18.0                  | TorchMemorySaver, optimizer step restore, local L2 norm, training argument fallback, MTP routing, NVRx compatibility and GDN THD context parallelism. Also handles optional routing replay, CPU parameter pinning and FP32 optimizer refresh on reload. |
| `megatron-bridge.patch`            | Megatron-Bridge v0.5.0                    | OmegaConf/remove_non_pickleables fix + allow existing qwen3_asr registrations in Transformers + Qwen3VL `mtp_kwargs` pass-through to `_postprocess`                                                                                                     |
| `megatron-adaptor.patch`           | MegatronAdaptor 26.2.0_core_r0.18.0       | profile argparse duplicate-registration guard                                                                                                                                                                                                           |
| `transformer-engine-npu.patch`     | TransformerEngineNPU 26.2.0_release_v2.17 | ring-attention write-back fast path and THD Ulysses a2a shape/order handling                                                                                                                                                                            |
| `mindspeed-ops.patch`              | MindSpeed-Ops 26.2.0                      | GDN chunk-index cache and NT de-specialization                                                                                                                                                                                                          |
| `sglang-npu.patch`                 | SGLang `9b4f4d02`                         | Adapt graph execution, DP routing, health checks, distributed weight updates, KV offload, BF16 MoE layout and PLE verification. Include GPT-OSS, DeepSeek V4.1, runtime I/O and Qwen4Exp vision support.                                                |
| `sgl-kernel-npu.patch`             | sgl-kernel-npu `2415c348`                 | Forward graph arguments, handle paused TorchMemorySaver allocations, isolate the standard operator vendor for training and build DeepEP for Ascend910_9392.                                                                                             |
| `hyper-multicore-ready-init.patch` | hyper-multicore `1065f23`                 | ready-state initialization race fix                                                                                                                                                                                                                     |

The Megatron patch supports `nvidia-resiliency-ext` 0.4.1 builds without `__version__`. Remove the NVRx fallback once all supported builds expose that attribute.

The NPU image installs `megatron-energon==7.2.2` and `multi-storage-client==0.25.0` with MindSpeed-Bridge. These releases support `psutil==6.0.0` and `filelock==3.32.7` without changes to package metadata.

The image applies one patch to [SGLang at 9b4f4d02](https://github.com/fishAndShrimp/sglang/tree/9b4f4d02a0b67e3ae2752395c1e9f55ee4f3f8c8) after installing the editable package and one patch to [sgl-kernel-npu at 2415c348](https://github.com/sgl-project/sgl-kernel-npu/tree/2415c348f5b1dbbd603acc07a42e19c150e2175b) before initializing its submodules.

The pinned SGLang fork adds 22 commits to [upstream `21ef22b4`](https://github.com/sgl-project/sglang/commit/21ef22b439ad573d7c0ead8cd38dc6b8bfdcb179). The NPU image assigns `1.0.0.dev0+g9b4f4d02` to this untagged snapshot. **Prefill/decode (PD) disaggregation is currently unsupported in this NPU image.**

The SGLang patch includes the paged prefill mask fix and the optional GPT-OSS inference paths. To use the CANN Lightning Indexer, set `SGL_KERNEL_NPU_SKIP_STANDARD_OPP=1` in `--train-env-vars`. This keeps specialized vendors available to training and leaves inference workers on their default search paths.

Keep `QWEN38_MEGA_MOE=0` for Qwen3.8 RL. Weight synchronization cannot export packed MegaMoE experts to rollout engines.

MindSpeed-Bridge is pinned to `5db3c559` for Qwen4Exp, including Qwen4-35B-A3B registration. After checkout, `mindspeed-bridge-qwen3-vl-gdn-backend.patch` selects the Qwen3-VL GDN backend from `MINDSPEED_BRIDGE_GDN_BACKEND` when set, and otherwise uses the Bridge configuration.

The `fsdp_turbo/` subdirectory contains the patches for `docker/Dockerfile.npu_turbo` (Megatron Core v0.16.1, Megatron-Bridge v0.3.1, MindSpeed-Ops `7ccec744`). Keep these patches separate from those used by the 26.2 image. The 26.2 NPU stack omits `mindspeed-bridge.patch`, `mindspeed-bridge-qwen4-exp.patch` and `torch-memory-saver.patch`.

Qwen4 custom operators are built from `ops-transformer feature/qwen4_exp` (`9024c37`). The image installs QSA (`qwen38_qsa`) and mHC (`mhc_tgr`) together from `qwen38-qsa-hc.run`.

`Dockerfile.npu` sets the Transformers version once through `TRANSFORMERS_VERSION`. It uses that version in MindSpeed-Bridge's `requirements.txt`, SGLang's `pyproject_npu.toml` and the final installation so `pip check` sees consistent metadata. The final image also pins `diffusers==0.43.0` and `tokenizers==0.23.3`. Runtime patches apply after dependency installation.

## DeepSeek V4.1 Flash GenRM on Ascend 910C

Use the matching Relax checkout on every node. Enable the DeepSeek V4.1 Flash ModelSlim W4A8 optimizations only for supported Ascend 910C engines. The Qwen4Exp vision encoder automatically transfers its own image and video shards with this image.

### Standalone multimodal GenRM

Build `docker/Dockerfile.npu` from this checkout so the installed SGLang includes the vision routing changes. Inside the image, use one 910C node with 16 visible logical devices and a DeepSeek V4.1 Flash ModelSlim W4A8 checkpoint that includes the vision tower and processor.

```bash
export GENRM_DIR=/path/to/DeepSeek-V4.1-Flash-W4A8
bash examples/models/deepseek-v41/scripts/start-genrm-910c.sh
```

The [launcher](../../examples/models/deepseek-v41/scripts/start-genrm-910c.sh) serves `http://127.0.0.1:31018/v1` with the default API alias `deepseek-v4.1-flash-1017`. Set `GENRM_MODEL_NAME`, `GENRM_HOST` or `GENRM_PORT` to override these defaults. On hosts with multiple interfaces, set `HOST_IP` and `HCCL_SOCKET_IFNAME` together. Pass `--dry-run` to inspect the command without loading the model.

The launcher uses TP16, EP16 and attention DP16. AscendOps routes image tokens with the vision-specific expert bias. Prefill quantizes the activations to INT8 before AllGather and carries their scales alongside them. Decode uses low-latency dispatch.

On 910C, `SGLANG_NPU_DSV41_FASTPATH=1` also fuses the final mHC multiply, add and BF16 conversion after FP32 batched matrix multiplication. Large INT8 Engram lookups read only rows owned by the local shard. On NPU, Engram uses `torch.where` for image token IDs and local row indices to avoid INT64 `MaskedFill` during graph capture. Unsupported layouts retain the existing implementations.

### Engine settings

| Feature       | Engine settings                                                                                                                                                                                               |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| DeepSeek V4.1 | `SGLANG_NPU_DSV41_FASTPATH` enables A3 model kernels, `SGLANG_NPU_DECODE_FASTPATH` handles decode metadata and `SGLANG_NPU_OFFLOAD_STATIC_BUFFERS` moves static buffers to host memory during offload.        |
| Runtime I/O   | `SGLANG_PROMETHEUS_USE_PWRITE` selects positional writes. `SGLANG_NPU_PROCESS_CACHE_DIR` separates compilation caches by node and process. `SGLANG_TRITON_CACHE_SEED` can point to a trusted read-only cache. |

Pass GenRM engine overrides as comma-separated `KEY=VALUE` pairs through the job environment. The GenRM manager applies the overrides to its engine actors. Keep control settings for the Serve replica separate.

```bash
export RELAX_GENRM_EXTRA_ENV_VARS='SGLANG_NPU_DSV41_FASTPATH=1,SGLANG_NPU_DECODE_FASTPATH=1'
```

`GENRM_HTTP_MAX_KEEPALIVE_CONNECTIONS` limits idle HTTP connections independently of active requests. `GENRM_OFFLOAD_RELEASE_TIMEOUT_S` sets the memory release deadline. Defaults are 2048 idle sockets and 120 seconds.

Set `RELAX_PARQUET_LAZY_READ=1` to index streaming Parquet input by metadata and load row groups on demand. This option defaults to off.
