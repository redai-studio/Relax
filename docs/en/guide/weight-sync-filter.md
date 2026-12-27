# Skip frozen Qwen PLE tables during weight synchronization

Frozen PLE tables in Qwen3.8 and Qwen4 can still be staged, converted, and sent on every weight update. Relax can omit these repeated operations after a receiver completes its first successful full synchronization. Other weights continue to update normally.

Currently, enable this feature only for frozen CPU PLE tables in Megatron Qwen3.8 / Qwen4 models. CPU offload describes where weights are stored, not whether they can update; configure freezing as well. This guide does not establish omission support for arbitrary frozen modules, LoRA, or DeepSeek Engram.

This feature is disabled by default. New or rebuilt receivers get a full first sync even if they loaded a checkpoint. The exception is a Qwen4 Rollout receiver that preloads PLE as described below. Rollout and raw ActorFwd / Reference consumers track bootstrap independently; a failed synchronization does not mark the consumer initialized.

## Qwen3.8 frozen PLE template

Megatron Qwen3.8 and Qwen4 share `--qwen-ple-skip-frozen-sync`, disabled by default. For Qwen3.8:

```bash
# Configure the training workers' environment, not only the submission shell.
export QWEN38_PLE_CPU_OFFLOAD=1

# Merge into the existing freeze list, preserving its rules; Qwen3.8 indexer shown here.
--train-env-vars '{"QWEN38_PLE_CPU_OFFLOAD":"1"}' \
--freeze-params-name-list 'self_attention\.indexer\.' '(^|\.)per_layer_embedding\.' \
--qwen-ple-skip-frozen-sync
```

Merge these settings into the existing Qwen3.8 RL configuration, preserving other `--train-env-vars` JSON fields and freeze rules. Do not repeat either argument: the last declaration replaces the earlier configuration.

`--qwen-ple-skip-frozen-sync` does not freeze or offload weights. It inspects the actual model and creates a PLE omission rule only when it finds the target tables and those tables are on CPU with `requires_grad=False` across training ranks. This includes tables stored as persistent buffers. If eligibility fails, the automatic rule is not enabled; passing the option alone does not establish the required freeze and device state.

A custom Ray launcher must include `QWEN38_PLE_CPU_OFFLOAD=1` in the training workers' runtime environment and propagate it to nested actors. Adjust any later assignment in the script that resets it to `0`.

This option selects only the large `ple_embedding.ngram_embedding.weight` table, rather than the entire PLE module. Other weights follow the ordinary update path. To disable omission, remove only `--qwen-ple-skip-frozen-sync` and retain the freezing and CPU offload settings.

## Qwen4 frozen PLE template

Qwen4-35B-A3B uses the existing Qwen4 Bridge and the model configuration in `scripts/models/qwen4-35B-A3B.sh`. Add the following configuration to a Qwen4 training command that has Rollout receivers:

```bash
# The current Megatron dependency shares this CPU offload variable with Qwen3.8.
export QWEN38_PLE_CPU_OFFLOAD=1

# Merge into existing arguments, preserving other train-env-vars fields and freeze rules.
--megatron-to-hf-mode bridge \
--train-env-vars '{"QWEN38_PLE_CPU_OFFLOAD":"1"}' \
--freeze-params-name-list 'self_attention\.indexer\.' '(^|\.)per_layer_embedding\.ple_embedding\.ngram_embedding\.weight$' \
--qwen-ple-skip-frozen-sync
```

This uses the same `--qwen-ple-skip-frozen-sync` option, table-name matching, and all-rank frozen/CPU checks as Qwen3.8. It omits only the large `ngram_embedding.weight` table, rather than the entire PLE module. Other PLE weights, including projections and convolutions, can continue to train and synchronize.

CPU offload still uses `QWEN38_PLE_CPU_OFFLOAD`, not `QWEN4_PLE_CPU_OFFLOAD`. `--train-env-vars` configures training workers; merge existing JSON fields instead of overwriting them with repeated declarations. Keep the model and dataset paths, parallelism, and resource allocation from the existing Qwen4 training configuration. The existing Qwen4 SFT script has no Rollout receivers and cannot validate weight synchronization omission.

The colocated Qwen4 OpenR1MM recipe adds `--sglang-qwen4-preload-ple` to `--sglang-load-format dummy` and `--sglang-ple-offload-embedding`. With the updated SGLang patch, each Rollout receiver reads the frozen PLE shards from the HF checkpoint at startup and after a rebuild. This skips the table even on the first sync and after reconnection. Raw ActorFwd / Reference consumers still require an initial full sync. Preloading applies only to a local same-source native Qwen4 (`qwen4_moe` / `qwen4_moe_text`) checkpoint (`--hf-checkpoint`, `--load` or fallback `--ref-load`, and any explicit `--sglang-hf-checkpoint` pointing to the same local directory); S3 URIs or mismatched top-level paths fall back to the initial full sync, whereas a `--sglang-config` override that changes a policy engine's `model_path` or sets a non-`dummy` `load_format` when top-level paths match raises a `ValueError` at engine startup.

## Rollout weight offload

When omission is combined with `--offload-rollout`, inference workers must preserve the weights they have received. Relax automatically enables SGLang's **whole-model CPU weight backup**, rather than backing up only the omitted PLE tables. This increases host memory use. Startup rejects SGLang overrides that disable this backup for the combination.

Full-async configurations without Rollout weight offload do not acquire a mandatory whole-model CPU backup just because omission is enabled. Initial full synchronization can still need substantial GPU staging memory; omitting later PLE transfers does not remove that initial requirement.

Omission does not change NCCL's RDMA / Socket network selection. Colocated LoRA adapter publication still sends the complete adapter; this feature does not omit individual adapter tensors. `--use-direct-gpu-weight-sync` is a separate colocate optimization and is not required to enable this feature.

Related guides: [Fully Async Training](./fully-async-training.md), [DCS](./distributed-checkpoint.md), and [Colocate weight update pipeline](./update-weights-pipeline.md).
