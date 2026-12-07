# Skip unchanged parameters during weight synchronization

Frozen parameters can still be staged, converted, and sent on every weight update. For weights that remain unchanged during training, Relax can omit these operations after a receiver completes its first successful full synchronization. Other weights continue to update normally.

This feature is disabled by default. The first synchronization always sends complete weights, including to receivers loaded from an existing checkpoint. New or rebuilt receivers receive full weights again. Rollout and raw ActorFwd / Reference consumers track bootstrap independently; a failed synchronization does not mark the consumer initialized.

## Generic configuration

Add `--weight-sync-skip-params` to an existing training command, followed by one or more regular expressions. Patterns use `re.search` against training-side parameter or persistent-buffer names. Megatron Bridge uses global Megatron names, rather than converted HF names.

For example, a Megatron multimodal model with `vision_model` and `vision_projection` modules can freeze and omit both modules:

```bash
--freeze-vision-model \
--freeze-vision-projection \
--weight-sync-skip-params '(^|\.)vision_model\.' '(^|\.)vision_projection\.'
```

Choose patterns from the actual training model's parameter names. This option does not freeze weights or check that every matched tensor remains unchanged. Selecting weights that still train leaves inference weights stale. Select both members of a fused projection pair so that filtering does not remove only part of the fused tensor.

## Qwen3.8 frozen PLE template

For Megatron Qwen3.8 PLE tables, prefer the dedicated option:

```bash
# Configure the training workers' environment, not only the submission shell.
export QWEN38_PLE_CPU_OFFLOAD=1

# Merge into the existing freeze list, preserving its rules; Qwen3.8 indexer shown here.
--freeze-params-name-list 'self_attention\.indexer\.' '(^|\.)per_layer_embedding\.' \
--qwen38-skip-frozen-ple-sync
```

Do not append a second `--freeze-params-name-list`: repeated declarations replace earlier rules with the last list.

`--qwen38-skip-frozen-ple-sync` does not freeze or offload weights. It inspects the actual model and creates a PLE omission rule only when it finds the target tables and those tables are on CPU with `requires_grad=False` across training ranks. This includes tables stored as persistent buffers. If eligibility fails, the automatic rule is not enabled; passing the option alone does not establish the required freeze and device state.

A custom Ray launcher must include `QWEN38_PLE_CPU_OFFLOAD=1` in the training workers' runtime environment and propagate it to nested actors. Adjust any later assignment in the script that resets it to `0`.

The dedicated option selects `ple_embedding.ngram_embedding.weight` tables, rather than the entire PLE module. Other weights follow the ordinary update path. With the generic option, the corresponding Megatron table pattern is:

```bash
--weight-sync-skip-params '(^|\.)per_layer_embedding\.ple_embedding\.ngram_embedding\.weight$'
```

Normally the dedicated option is sufficient; there is no need to add this generic pattern as well.

### Eight-layer, 16-H20 GRPO example

Use a Relax training image with Qwen3.8 support and a dedicated two-node Ray cluster with eight H20 GPUs per node. The paths below are examples. Every node must be able to access the model, dataset, and checkpoint roots.

```bash
export MODEL_DIR=/shared/models/Qwen3.8-Flash-Next-8L
export DATA_DIR=/shared/data
export SAVE_DIR=/shared/checkpoints/qwen38
export RAY_ADDRESS='<ray-head-ip>:6379'
export RAY_DASHBOARD_ADDRESS='http://<ray-head-ip>:8265'

export EXP_NAME=qwen38-8l-grpo-ple-skip
export QWEN38_SKIP_FROZEN_PLE_SYNC=1
unset RAY_NO_WAIT
bash scripts/entrypoint/ray-job.sh scripts/training/text/run-qwen38-flash-next-8l-16xgpu-async.sh
```

`MODEL_DIR` points directly to the actual eight-layer HF checkpoint, including complete PLE tables. `DATA_DIR` must contain `dapo-math-17k/dapo-math-17k.jsonl`. The script configures PLE freezing, CPU offload, and worker environment propagation, and adds `--qwen38-skip-frozen-ple-sync` when the toggle is `1`.

The script uses GRPO and full-async with eight Actor GPUs, four Rollout GPUs, two Reference GPUs, and two ActorFwd GPUs: 16 in total. Actor uses TP8, Rollout TP4, and Reference / ActorFwd TP2. Defaults are three rollout partitions with two optimizer updates each, without evaluation or dynamic reward filtering. This is not a resource template for the complete 48-layer model.

The script defaults `QWEN38_SKIP_FROZEN_PLE_SYNC` to `1`, whereas the dedicated CLI option is disabled by default. To disable omission while retaining freezing and CPU offload:

```bash
export EXP_NAME=qwen38-8l-grpo-full-sync
export QWEN38_SKIP_FROZEN_PLE_SYNC=0
unset RAY_NO_WAIT
bash scripts/entrypoint/ray-job.sh scripts/training/text/run-qwen38-flash-next-8l-16xgpu-async.sh
```

Use separate `EXP_NAME` values for independent comparisons to avoid loading another run's checkpoint. The script saves and resumes from `$SAVE_DIR/$EXP_NAME`. Unset `RAY_NO_WAIT` or set it to an empty value to block until the Ray Job finishes. Any nonempty value, including `0`, submits asynchronously.

## Qwen4 frozen PLE template

Qwen4-35B-A3B uses the existing Qwen4 Bridge and the model configuration in `scripts/models/qwen4-35B-A3B.sh`. Add the following configuration to a Qwen4 training command that has Rollout receivers:

```bash
# The current Megatron dependency shares this CPU offload variable with Qwen3.8.
export QWEN38_PLE_CPU_OFFLOAD=1

# Merge into existing arguments, preserving other train-env-vars fields and freeze rules.
--megatron-to-hf-mode bridge \
--train-env-vars '{"QWEN38_PLE_CPU_OFFLOAD":"1"}' \
--freeze-params-name-list 'self_attention\.indexer\.' '(^|\.)per_layer_embedding\.ple_embedding\.ngram_embedding\.weight$' \
--qwen4-skip-frozen-ple-sync
```

`--qwen4-skip-frozen-ple-sync` is disabled by default. It reuses the same table-name matching and all-rank frozen/CPU checks as the Qwen3.8 option. It omits only the large `ngram_embedding.weight` table, rather than the entire PLE module. Other PLE weights, including projections and convolutions, can continue to train and synchronize. There is no need to add the Qwen3.8 option or repeat the generic omission pattern.

CPU offload still uses `QWEN38_PLE_CPU_OFFLOAD`, not `QWEN4_PLE_CPU_OFFLOAD`. `--train-env-vars` configures training workers; merge existing JSON fields instead of overwriting them with repeated declarations. Keep the model and dataset paths, parallelism, and resource allocation from the existing Qwen4 training configuration. The existing Qwen4 SFT script has no Rollout receivers and cannot validate weight synchronization omission.

Qwen4 retains the initial full synchronization, full synchronization after receiver replacement, and backup requirements for inference weight offload. This option does not change model loading or weight mappings and does not automatically omit arbitrary frozen parameters.

## Rollout weight offload

When omission is combined with `--offload-rollout`, inference workers must preserve the weights they have received. Relax automatically enables SGLang's **whole-model CPU weight backup**, rather than backing up only the omitted PLE tables. This increases host memory use. Startup rejects SGLang overrides that disable this backup for the combination.

Full-async configurations without Rollout weight offload do not acquire a mandatory whole-model CPU backup just because omission is enabled. Initial full synchronization can still need substantial GPU staging memory; omitting later PLE transfers does not remove that initial requirement.

Omission does not change NCCL's RDMA / Socket network selection. Colocated LoRA adapter publication still sends the complete adapter and does not apply the generic rule to individual adapter tensors. `--use-direct-gpu-weight-sync` is a separate colocate optimization and is not required to enable this feature.

Related guides: [Fully Async Training](./fully-async-training.md), [DCS](./distributed-checkpoint.md), and [Colocate weight update pipeline](./update-weights-pipeline.md).
