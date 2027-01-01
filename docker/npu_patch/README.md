# NPU patches (26.2.0 / core_r0.18.0)

Megatron and FSDPTurbo share [Dockerfile.npu](../Dockerfile.npu), Torch 2.13, Transformers 5.26 and the same inference stack on Ascend 910C. The Dockerfile pins each component with `ARG *_COMMIT`.

| Patch                              | Target repository                         | Applied at image build                                                                                                                                                                                                                                                                                                                                               |
| ---------------------------------- | ----------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `megatron.patch`                   | Megatron-LM core_v0.18.0                  | TorchMemorySaver, optimizer step restore, local L2 norm, training argument fallback, MTP routing, NVRx compatibility, GDN THD context parallelism and NPU-safe `SelfAttention._apply_output_gate`. Also handles optional routing replay, CPU parameter pinning and FP32 optimizer refresh on reload.                                                                 |
| `megatron-bridge.patch`            | Megatron-Bridge v0.5.0                    | OmegaConf/remove_non_pickleables fix, existing qwen3_asr registrations, Qwen3VL `mtp_kwargs` pass-through, verbatim `muse_glimmer/*` backport from upstream `137121984` (drop once `Dockerfile.npu` upgrades `MEGATRON_BRIDGE_COMMIT` >= `137121984`), `SafeTensorsStateSource.load_tensors` CPU `.clone()` for Ascend `devmm` H2D and grouped import-cache eviction |
| `megatron-adaptor.patch`           | MegatronAdaptor 26.2.0_core_r0.18.0       | profile argparse duplicate-registration guard                                                                                                                                                                                                                                                                                                                        |
| `transformer-engine-npu.patch`     | TransformerEngineNPU 26.2.0_release_v2.17 | ring-attention write-back, THD Ulysses a2a shape/order handling, 256-split MoE row map and causal sliding-window attention (`sparse_mode=4` + compressed mask, explicit causal-only & `cp_size > 1` guards)                                                                                                                                                          |
| `mindspeed.patch`                  | MindSpeed `d0d5955b`                      | Preserve active build locks when workers share an explicit `TORCH_EXTENSIONS_DIR`.                                                                                                                                                                                                                                                                                   |
| `mindspeed-ops.patch`              | MindSpeed-Ops `b1ef3adc`                  | Retry early Triton backend detection and keep the GDN chunk-index cache and NT de-specialization.                                                                                                                                                                                                                                                                    |
| `mindspeed-bridge.patch`           | MindSpeed-Bridge `5db3c559`               | Allow overriding the Qwen3-VL GDN backend.                                                                                                                                                                                                                                                                                                                           |
| `fsdpturbo.patch`                  | FSDPTurbo `4f310843`                      | Adapt sharding, context parallelism, packed execution, MTP and chunked loss to the shared dependencies.                                                                                                                                                                                                                                                              |
| `sglang-npu.patch`                 | SGLang `9b4f4d02`                         | Adapt graph execution, DP routing, health checks, distributed weight updates, bounded DP copies, KV offload, BF16 MoE layout, PLE verification, non-MLA sink-free hybrid SWA FIA/mask routing and NPU-safe `continue_generation` cache stats. Include GPT-OSS, DeepSeek V4.1, runtime I/O and Qwen4Exp vision support.                                               |
| `sgl-kernel-npu.patch`             | sgl-kernel-npu `2415c348`                 | Forward graph arguments, handle paused TorchMemorySaver allocations, isolate the standard operator vendor for training, build DeepEP for Ascend910_9392 and support PLE widths of 8192 and 10240.                                                                                                                                                                    |
| `hyper-multicore-ready-init.patch` | hyper-multicore `1065f23`                 | ready-state initialization race fix                                                                                                                                                                                                                                                                                                                                  |

The Megatron patch supports `nvidia-resiliency-ext` 0.4.1 builds without `__version__`. Remove the NVRx fallback once all supported builds expose that attribute.

For Megatron GDN context parallelism, `RELAX_GDN_A2A_ALIGN_BYTES` pads each all-to-all peer payload to the requested byte boundary (default `512`; `0` disables padding), and section packing fuses the projection-channel collectives. `RELAX_GDN_LOCAL_GATE=1` (the default) keeps the output gate on its CP sequence shard and applies the head-shared norm and gate after HP-to-CP; set it to `0` to exchange the gate with the other projection channels. THD sequence permutations use inverse-index gathers in backward. These changes are no-ops at CP=1, and local gating falls back to the full exchange when `out_norm` is not head-shared.

The NPU image installs `megatron-energon==7.2.2` and `multi-storage-client==0.25.0` with MindSpeed-Bridge. These releases support `psutil==6.0.0` and `filelock==3.32.7` without changes to package metadata.

The image applies one patch to [SGLang at 9b4f4d02](https://github.com/fishAndShrimp/sglang/tree/9b4f4d02a0b67e3ae2752395c1e9f55ee4f3f8c8) after installing the editable package and one patch to [sgl-kernel-npu at 2415c348](https://github.com/sgl-project/sgl-kernel-npu/tree/2415c348f5b1dbbd603acc07a42e19c150e2175b) before initializing its submodules.

The pinned SGLang fork adds 22 commits to [upstream `21ef22b4`](https://github.com/sgl-project/sglang/commit/21ef22b439ad573d7c0ead8cd38dc6b8bfdcb179). The NPU image assigns `1.0.0.dev0+g9b4f4d02` to this untagged snapshot. **Prefill/decode (PD) disaggregation is currently unsupported in this NPU image.**

The SGLang patch includes the paged prefill mask fix and the optional GPT-OSS inference paths. To use the CANN Lightning Indexer, set `SGL_KERNEL_NPU_SKIP_STANDARD_OPP=1` in `--train-env-vars`. This keeps specialized vendors available to training and leaves inference workers on their default search paths.

Keep `QWEN38_MEGA_MOE=0` for Qwen3.8 RL. Weight synchronization cannot export packed MegaMoE experts to rollout engines.

MindSpeed-Bridge is pinned to `5db3c559` for Qwen4Exp, including Qwen4-35B-A3B registration. After checkout, `mindspeed-bridge.patch` selects the Qwen3-VL GDN backend from `MINDSPEED_BRIDGE_GDN_BACKEND` when set, and otherwise uses the Bridge configuration.

Build from the repository root with `docker build -f docker/Dockerfile.npu -t relax-npu:cann92 .`. Keep one patch set under `docker/npu_patch/`. The FSDPTurbo example selects the training backend and isolates the CANN operator vendor through `--train-env-vars`.

Both backends use the QSA and QHC operators from `ops-transformer` at `9024c373`. `ops-transformer-qsa-grad.patch` limits 910C grouped QSA backward reads of K/V and writes of dK/dV to the current document. The image installs the native vendor from `qwen38-qsa-hc.run` and the matching `cann_ops_transformer.ops` bindings. The FSDPTurbo selectors are `attention_implementation: ascendc_grouped` and `qhc_implementation: ascendc`. The Megatron selector for fused QHC is `QWEN38_HC_IMPL=npu`.

`Dockerfile.npu` sets the Transformers version once through `TRANSFORMERS_VERSION`. It uses that version in MindSpeed-Bridge's `requirements.txt`, SGLang's `pyproject_npu.toml`, FSDPTurbo's `pyproject.toml` and the final installation so `pip check` sees consistent metadata. The final image also pins `diffusers==0.43.0` and `tokenizers==0.23.3`. Runtime patches apply after dependency installation.

## Qwen4 training and rollout on Ascend 910C

SGLang loads `qwen4_moe` and `qwen4_moe_text` checkpoints through its Qwen4Exp parser. The mapping is local to SGLang so Megatron still sees the original model type. For pre-tokenized image prompts with `SGLANG_MM_AVOID_RETOKENIZE=1`, SGLang expands the placeholders from the processed image grid and preserves the original text token IDs.

Qwen4-35B uses the native BF16 hyperconnection path (hidden size 2048, rank 256) and skips CUDA JIT normalization on NPU. The fused NPU mix and combine kernels still handle the 4 × 2560 BF16 layout with rank 320. Dummy initialization keeps the n-gram embedding scale at one because BF16 weight updates omit the scale. The PLE short convolution accepts 8192 or 10240 channels with dilation 3 and four taps.

TransformerEngineNPU builds the MoE row map one source chunk at a time for 256 contiguous splits on NPU. Other layouts use the original kernel.

## DeepSeek V4.1 Flash GenRM on Ascend 910C

Use the matching Relax checkout on every node. Enable the DeepSeek V4.1 Flash ModelSlim W4A8 optimizations only for supported Ascend 910C engines. The Qwen4Exp vision encoder automatically transfers its own image and video shards with this image.

### Multimodal inference

Build `docker/Dockerfile.npu` from this checkout and use a DeepSeek V4.1 Flash ModelSlim W4A8 checkpoint that includes the vision tower and processor. Use `--moe-a2a-backend ascend_ops` and omit `--language-model-only` for image inputs. AscendOps routes image tokens with the vision-specific expert bias. Prefill quantizes activations to INT8 before AllGather. A single local route preserves row order and sends the scale of each row for reuse during global routing. Decode uses low-latency dispatch.

On 910C, `SGLANG_NPU_DSV41_FASTPATH=1` also fuses the final mHC multiply, add and BF16 conversion after FP32 batched matrix multiplication for the 4 × 5120 mHC residual. Large INT8 Engram lookups use 64-bit offsets and read only rows owned by the local shard. On NPU, Engram uses `torch.where` for image token IDs and local row indices to avoid INT64 `MaskedFill` during graph capture. Unsupported layouts retain the existing implementations.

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
