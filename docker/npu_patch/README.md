# NPU patches (26.2.0 / core_r0.18.0)

Target versions and commit pins are the `ARG *_COMMIT` values in `Dockerfile.npu`.

| Patch                               | Target repository                         | Applied at image build                                                                                                                                                                                                                                  |
| ----------------------------------- | ----------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `megatron.patch`                    | Megatron-LM core_v0.18.0                  | TorchMemorySaver, optimizer step restore, local L2 norm, training argument fallback, MTP routing, NVRx compatibility and GDN THD context parallelism. Also handles optional routing replay, CPU parameter pinning and FP32 optimizer refresh on reload. |
| `megatron-bridge.patch`             | Megatron-Bridge v0.5.0                    | OmegaConf/remove_non_pickleables fix + qwen3_asr registration compatibility with transformers 5.16.1 + Qwen3VL `mtp_kwargs` pass-through to `_postprocess`                                                                                              |
| `megatron-adaptor.patch`            | MegatronAdaptor 26.2.0_core_r0.18.0       | profile argparse duplicate-registration guard                                                                                                                                                                                                           |
| `transformer-engine-npu.patch`      | TransformerEngineNPU 26.2.0_release_v2.17 | ring-attention write-back fast path and THD Ulysses a2a shape/order handling                                                                                                                                                                            |
| `mindspeed-ops.patch`               | MindSpeed-Ops 26.2.0                      | GDN chunk-index cache and NT de-specialization                                                                                                                                                                                                          |
| `sglang-npu.patch`                  | SGLang `9b4f4d02`                         | Pin Transformers 5.16.1 and retain graph, DP routing, health check and distributed weight update compatibility                                                                                                                                          |
| `sglang-npu-kv-offload.patch`       | SGLang `9b4f4d02`                         | Coordinate KV cache flushes, memory offload and weight updates                                                                                                                                                                                          |
| `sglang-npu-fix-acc-9b4f4d02.patch` | SGLang `9b4f4d02`                         | Correct BF16 MoE weight layout and Ascend PLE verification                                                                                                                                                                                              |
| `sglang-npu-genrm.patch`            | SGLang `9b4f4d02`                         | Add GPT-OSS inference paths and guard the attention mask for paged prefill                                                                                                                                                                              |
| `sglang-npu-dsv41-a3.patch`         | SGLang `9b4f4d02`                         | Add opt-in DeepSeek V4.1 Flash A3 kernels and offload support                                                                                                                                                                                           |
| `sglang-runtime-io.patch`           | SGLang `9b4f4d02`                         | Isolate compilation caches, support positional metric writes and defer Qwen4Exp vision transfers                                                                                                                                                        |
| `sgl-kernel-npu.patch`              | sgl-kernel-npu `2415c348`                 | Forward graph arguments, handle paused TorchMemorySaver allocations and isolate the standard operator vendor for training                                                                                                                               |
| `sgl-kernel-npu-deepep-9392.patch`  | sgl-kernel-npu `2415c348`                 | Support Ascend910_9392 in DeepEP builds                                                                                                                                                                                                                 |
| `hyper-multicore-ready-init.patch`  | hyper-multicore `1065f23`                 | ready-state initialization race fix                                                                                                                                                                                                                     |

The NPU image installs `megatron-energon==7.2.2` and `multi-storage-client==0.25.0` with MindSpeed-Bridge. These releases support `psutil==6.0.0` and `filelock==3.32.7` without changes to package metadata.

The image applies the six SGLang patches in the order shown above to [SGLang at 9b4f4d02](https://github.com/fishAndShrimp/sglang/tree/9b4f4d02a0b67e3ae2752395c1e9f55ee4f3f8c8).

MindSpeed-Bridge is pinned to `91a7a616` for Qwen4Exp. After checkout, `mindspeed-bridge-qwen3-vl-gdn-backend.patch` selects the Qwen3-VL GDN backend from `MINDSPEED_BRIDGE_GDN_BACKEND` when set, and otherwise uses the Bridge configuration. The same patch updates the checkout's `requirements.txt` to the image's `transformers==5.16.1` pin before the editable install.

The `fsdp_turbo/` subdirectory contains the patches for `docker/Dockerfile.npu_turbo` (Megatron Core v0.16.1, Megatron-Bridge v0.3.1, MindSpeed-Ops `7ccec744`). Keep these patches separate from those used by the 26.2 image. The 26.2 NPU stack omits `mindspeed-bridge.patch`, `mindspeed-bridge-qwen4-exp.patch` and `torch-memory-saver.patch`.

Qwen4 custom operators are built from `ops-transformer feature/qwen4_exp` (`9024c37`). The image installs QSA (`qwen38_qsa`) and mHC (`mhc_tgr`) together from `qwen38-qsa-hc.run`.

The final image pins `transformers==5.16.1` and `tokenizers==0.23.3` (transformers 5.16.1 requires `tokenizers>=0.23.1,<0.24.0`).

## DeepSeek V4.1 Flash GenRM on Ascend 910C

Use the matching Relax checkout on every node. Enable the DeepSeek V4.1 Flash ModelSlim W4A8 optimizations only for supported Ascend 910C engines. The Qwen4Exp vision encoder automatically transfers its own image and video shards with this image.

| Patch                       | Engine settings                                                                                                                                                                                               |
| --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `sglang-npu-dsv41-a3.patch` | `SGLANG_NPU_DSV41_FASTPATH` enables A3 model kernels, `SGLANG_NPU_DECODE_FASTPATH` handles decode metadata and `SGLANG_NPU_OFFLOAD_STATIC_BUFFERS` moves static buffers to host memory during offload.        |
| `sglang-runtime-io.patch`   | `SGLANG_PROMETHEUS_USE_PWRITE` selects positional writes. `SGLANG_NPU_PROCESS_CACHE_DIR` separates compilation caches by node and process. `SGLANG_TRITON_CACHE_SEED` can point to a trusted read-only cache. |

Pass GenRM engine overrides as comma-separated `KEY=VALUE` pairs through the job environment. The GenRM manager applies the overrides to its engine actors. Keep control settings for the Serve replica separate.

```bash
export RELAX_GENRM_EXTRA_ENV_VARS='SGLANG_NPU_DSV41_FASTPATH=1,SGLANG_NPU_DECODE_FASTPATH=1'
```

`GENRM_ADMISSION_CONFIG` is a JSON string for the Serve replica. Only enable it for the text `/generate` path with matching attention DP lanes. For eight routable lanes, an example is `{"lanes":8,"limit":256,"refill":183}`. The limits apply per endpoint and replica. The scheduler estimates prefix reuse from 128-token page fingerprints and clears idle history on offload. An empty value keeps the existing routing.

`GENRM_HTTP_MAX_KEEPALIVE_CONNECTIONS` limits idle HTTP connections independently of active requests. `GENRM_OFFLOAD_RELEASE_TIMEOUT_S` sets the memory release deadline. Defaults are 2048 idle sockets and 120 seconds.

Set `RELAX_PARQUET_LAZY_READ=1` to index streaming Parquet input by metadata and load row groups on demand. This option defaults to off.
