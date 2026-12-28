# SFT Training

For text-only continued pretraining, see [CPT Training](cpt-training.md). It reuses this pipeline through `--sft-training-mode cpt`.

This guide shows the end-to-end supervised fine-tuning (SFT) workflow in Relax. It covers generative SFT with the current scripts under [`scripts/training/sft/`](../../../scripts/training/sft/), native sequence-classification SFT under [`examples/seq_cls_sft/`](../../../examples/seq_cls_sft/), model and data preparation, launch commands, and practical tuning.

Make sure you have completed [Installation](./installation.md) before running the commands below.

## Overview

SFT is enabled with `--loss-type sft`. In this mode, Relax starts an SFT producer that reads `--prompt-data`, renders samples through the model chat template, writes packed samples into TransferQueue, and trains the Megatron actor. The default `--task-type causal_lm` trains the language-model head, runs PPL evaluation when `--eval-interval` is set, and can use the Rollout role for periodic generative prediction through `--sft-predict-interval`. Native classification uses `--task-type seq_cls`, replaces the vocabulary head with a classification head, and evaluates classification loss and metrics without a Rollout role.

The current launch scripts use `ray job submit` and auto-source [`scripts/entrypoint/local.sh`](../../../scripts/entrypoint/local.sh) when no external entrypoint has already prepared the Ray environment.

## Scripts

| Script | Dataset | Model | Default resources | Notes |
| --- | --- | --- | --- | --- |
| [`run-qwen3.5-9B-math-8xgpu.sh`](../../../scripts/training/sft/run-qwen3.5-9B-math-8xgpu.sh) | `OpenMathReasoning-mini` | `Qwen3.5-9B` | 8 GPU actor plus SFT producer and Rollout | Text SFT with `problem` -> `generated_solution`, PPL eval, and predict. |
| [`run-qwen3-vl-4B-math-8xgpu.sh`](../../../scripts/training/sft/run-qwen3-vl-4B-math-8xgpu.sh) | `OpenMathReasoning-mini` | `Qwen3-VL-4B-Instruct` | 8 GPU actor plus SFT producer and Rollout | Text-only math SFT using a VL checkpoint. |
| [`run-qwen3-vl-4B-pokemon-8xgpu.sh`](../../../scripts/training/sft/run-qwen3-vl-4B-pokemon-8xgpu.sh) | `pokemon-gpt4o-captions` | `Qwen3-VL-4B-Instruct` | 8 GPU actor plus SFT producer and Rollout | Multimodal image SFT with two parquet files and prefetch enabled. |
| [`run-qwen3-vl-4B-pokemon-1xgpu.sh`](../../../scripts/training/sft/run-qwen3-vl-4B-pokemon-1xgpu.sh) | `pokemon-gpt4o-captions` | `Qwen3-VL-4B-Instruct` | 1 GPU actor plus SFT producer | Low-resource Pokemon SFT with CPU optimizer offload. |
| [`run-qwen3.5-35B-A3B-mtp-sft-16xgpu.sh`](../../../scripts/training/sft/run-qwen3.5-35B-A3B-mtp-sft-16xgpu.sh) | `OpenMathReasoning-mini` | `Qwen3.5-35B-A3B` | 16 GPU actor plus SFT producer | Advanced MTP SFT. Many knobs are exposed as environment variables. |
| [`run-qwen3.5-9B-classification-sft-8xgpu.sh`](../../../examples/seq_cls_sft/run-qwen3.5-9B-classification-sft-8xgpu.sh) | SST-2, AG News, or GoEmotions | `Qwen3.5-9B` | 8 GPU actor plus SFT producer | Full-parameter binary, multiclass, or multilabel sequence-classification SFT. |
| [`run-qwen3.5-35B-A3B-classification-lora-sft-8xgpu.sh`](../../../examples/seq_cls_sft/run-qwen3.5-35B-A3B-classification-lora-sft-8xgpu.sh) | SST-2, AG News, or GoEmotions | `Qwen3.5-35B-A3B` | 8 GPU actor plus SFT producer | LoRA sequence-classification SFT; defaults to GoEmotions. |
| [`run-qwen38-flash-next-fp8-32xgpu.sh`](../../../examples/models/qwen3.8-flash-next/scripts/run-qwen38-flash-next-fp8-32xgpu.sh) | User-provided messages, tools, and images | `Qwen3.8-Flash-Next` | 32 GPU actor across four nodes plus SFT producer | Backbone MoE MXFP8 with trainable PLE, vision, and MTP. Uses an existing Ray cluster. |

## Megatron activation offload and prefetch (experimental)

On the Megatron BF16 backend, `--checkpoint-offload-mib` applies to any decoder block using the shared full-recompute path (`TransformerBlock`, `HybridStack`, and `Qwen3VLTransformerBlock`) and coexists with `--custom-megatron-before-train-step-hook-path`. Use a Relax image that includes the Megatron patch from this revision. For the Qwen4-35B-A3B example on a single eight-GPU node with Ray running, set `MODEL_DIR` to the model directory and `DATA_PATH` to a JSONL file with a `messages` field, then run:

```bash
bash scripts/training/sft/run-qwen4-35B-A3B-vl-lora-sft-8xgpu-activation-offload.sh
```

Keep `--recompute-granularity full` in the BF16 training command and add `--checkpoint-offload-mib 65536`. The default of `0` preserves ordinary recomputation. A positive value enables offload and prefetch and sets the pinned host memory budget in MiB per GPU. The eight-GPU example reserves 512 GiB in total.

| Arguments appended to the command | Eligible decoder layers |
| --- | --- |
| `--recompute-method uniform --recompute-num-layers 2` | All layers in groups of two, including a shorter final group. The example defaults to one layer per group. |
| `--recompute-method block --recompute-num-layers 20` | The first 20 layers on each pipeline stage. Remaining layers stay resident on the GPU. |

The first few groups provide a pinned memory estimate. All ranks use the same prefix based on the most constrained rank and recompute the remaining eligible groups. During calibration or when sequences grow, some activations in a group already in progress can stay on the GPU. The budget limits pinned host memory only.

Backward prefetches one layer ahead, including when it crosses from a resident or recomputed layer to the last offloaded layer. With `MoEAlltoAllTokenDispatcher`, small routing metadata can bypass the copy engine through a mapped pinned-memory buffer. Gated residual mixers still recompute locally. MTP stacks that share the decoder configuration retain their resident graph.

The eight-GPU example enables fixed-shape QSA pooling by default. Set `RELAX_QWEN38_QSA_CPU_LAYOUT=0` to disable it. The example uses eight threads to register pinned memory unless you already set `PYTORCH_ALLOC_CONF` or `PYTORCH_CUDA_ALLOC_CONF`.

Before scaling up, compare resident training, full recomputation and offload on the same samples. Match the actual and padded token counts per step, parallelism and optimizer updates. Check gradients and parameter updates, peak allocated memory across ranks, and both first-step and steady-state times. A timely prefetch can still incur packing and transfer overhead. Avoid combining this feature with FP8/FP4, CUDA graphs, FSDP or other activation offload modes.

## MiMo-V2.6-Pro BF16 SFT

This recipe trains all 70 language layers and freezes the vision tower and projector. Use a trusted BF16 checkpoint with separate Q, K and V projections, the MiMo model code and the tokenizer. The training image needs DeepEP and Transformer Engine with fused router, permutation and cross-entropy support.

On an existing Ray cluster, set `RAY_ADDRESS` to the GCS address and `RAY_DASHBOARD_ADDRESS` to the Jobs HTTP endpoint. Set `DRY_RUN=1` to inspect the arguments without submitting a job. All nodes need access to the checkpoint, data, images and output directory.

```bash
bash scripts/training/sft/run-mimo-v2.6-pro-sft-128k-160xgpu.sh \
    "$MODEL_DIR" "$TRAIN_JSONL" "$SAVE_DIR"
```

The recipe trains for one epoch with a 128K context window. It uses TP8, PP5, CP4 (A2A), and EP32 across 160 GPUs. The five pipeline stages contain 10, 14, 14, 16, and 16 decoder layers. It supervises trainable assistant messages after the last user message, including tool calls. The distributed and TransferQueue timeouts both default to 30 minutes.

Each row contains `messages`, with `images` and `tools` as needed. For MiMo, supply reasoning in either `reasoning_content` or a leading `<think>…</think>` block. Set `metadata.chat_template_kwargs.enable_thinking` to `false` for rows where the template prefills the empty thinking block. An explicit `metadata.apply_chat_template_kwargs.enable_thinking` takes precedence.

The training log reports estimated TFLOP/s per GPU in `perf/actor_train_tflops` and its ratio to device peak throughput in `perf/mfu/actor_train`. MiMo V2 counts full and sliding-window attention separately for each sample length and counts only the selected experts in each MoE feed-forward layer. The estimate counts a single forward pass through the frozen vision tower and projector. It excludes padding, recomputation and work duplicated across parallel ranks.

## Qwen3.8 Flash Next: MoE FP8 with trainable PLE, vision, and MTP

This recipe uses Blackwell MXFP8 for the backbone's routed and shared expert GEMMs. `PARAM_STORAGE=bf16` (default) retains BF16 model parameters; `PARAM_STORAGE=fp8` stores the selected expert parameters as TE MXFP8 tensors. Both modes use FP32 master weights and gradient accumulation. GDN, QSA, PLE, vision, and MTP retain their original compute precision and parameter storage. This boundary matters: a TP4 GDN projection has local width 4120, which does not satisfy MXFP8's 32-element alignment.

The complete PLE n-gram table and its projections are trainable. The script disables both PLE CPU offload, which stores the table as a buffer, and the streamed PLE path that requires frozen parameters. Vision encoder and projector remain trainable. One MTP layer uses loss scaling 0.1 with `--mtp-detach-paths none`. Only the QSA indexers are frozen, as required by the Mixed Stage-1 attention path.

Keep `RELAX_DISABLE_VISION_BRANCH_SYNC=0` when vision is trainable. Even an all-text batch needs the minimal dummy vision pass with a zero loss dependency so overlapped gradient synchronization sees every trainable parameter.

The recipe sets `CUDA_MODULE_LOADING=EAGER` through `--train-env-vars` before train actors import CUDA modules. This avoids the kernel-loading stall observed during the first SwiGLU backward after native checkpoint restore. Only train actors receive this setting, which can increase their initialization time. See [CUDA lazy loading](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#lazy-loading) for the loading behavior.

Use a compatible Megatron/Bridge image containing the Qwen4Exp model, HybridEP, and MCore's TE per-module precision API. The script uses TP2/PP4/CP1/EP8/ETP1, sequence parallelism, and layout `Et*12|t*14|t*14|t*8mL`. Set `QWEN38_PP_LAYOUT` to adjust stage sizes for the PLE table and vision tower. QSA uses the grouped long-document backend. See [Qwen3.8 QSA](./qwen38-qsa.md) for attention details.

The [Megatron patch in the Relax image](../../../docker/patch/megatron/20260915-4a4de8657.patch) handles the empty extra state TE 2.18 returns when saving MXFP8 grouped layers.

To initialize MXFP8 expert storage from a **native BF16 Megatron checkpoint** with this distributed Adam recipe, pass `--load "$NATIVE_DCP" --no-load-optim --load-main-params-from-ckpt`. These flags initialize FP32 master shards directly from the saved BF16 model tensors before the first update. Include both flags when using `--finetune` for this conversion. For a full native resume, load the saved optimizer state. For a fresh HF import, set `MODEL_DIR` and leave `--load-main-params-from-ckpt` unset.

Launch from the repository root on a head or worker node of the target Ray cluster, with local Ray discovery pointing to that cluster. `ray-job.sh` calls `ray list nodes`; setting a remote dashboard address alone does not support submission from an arbitrary machine. Set paths and the verified cross-node network interface:

```bash
export MODEL_DIR=/models/Qwen3.8-Flash-Next
export DATA_DIR=/datasets/train.jsonl
export SAVE_DIR=/checkpoints/qwen38-sft
export RAY_JOBS_ADDRESS='http://<ray-head>:8265'
export RELAX_HYBRID_EP_COMMIT='<installed-hybridep-commit>'
export GLOO_SOCKET_IFNAME='<verified-cross-node-interface>'

bash examples/models/qwen3.8-flash-next/scripts/run-qwen38-flash-next-fp8-32xgpu.sh
```

`NCCL_SOCKET_IFNAME` defaults to the supplied Gloo interface and can be set separately. The launcher uses `ray-job.sh`, skips cluster-wide cleanup, and waits for its job by default. Use an idle cluster with no conflicting Relax Serve applications. Set `RAY_NO_WAIT=1` only when monitoring the submitted job separately. `DRY_RUN=1` prints the effective arguments and runtime environment without submitting a job.

The JSONL fields are `messages`, `tools`, and optional `images`; the producer applies the checkpoint's chat template while preserving thinking content. Image paths must be readable by both the producer and training ranks. Invalid image samples raise an error. Samples exceeding the configured context are skipped, so inspect accepted-sample counts when choosing a context limit.

Recipe defaults are `SEQ_LEN=131072`, `GLOBAL_BATCH_SIZE=128`, `IMAGE_MAX_TOKENS=128`, `NUM_STEPS=50`, and `SAVE_INTERVAL=50`. Start with a small valid dataset and measure the first stage's training peak memory before increasing context or batch size. FP8 GEMMs do not remove the PLE table's BF16 parameters, FP32 gradients, or Adam state. A full native checkpoint with FP32 master weights and Adam moments is approximately 2.6 TB for this model; reserve space for the two retained checkpoints and a new write. Loading full optimizer state can use more temporary GPU memory than training, so include checkpoint recovery in capacity validation.

Load and save use the stable path `SAVE_DIR/EXP_NAME`. The default experiment name includes the precision, so `PRECISION=bf16` starts a separate reference experiment. Explicit experiment names must also remain distinct across independent comparisons. Resume with the same experiment, data snapshot, batch/context settings, template, and planned `NUM_STEPS`; the native checkpoint restores optimizer/scheduler/RNG state, while the SFT data boundary restores the input cursor. Each invocation creates a new ClearML task name.

Use the [CUDA 13 Blackwell image built from this revision](../../../docker/README.md) on every node. Its Megatron patch includes FP32 master initialization, parameter synchronization, and scale-aware import for Qwen3.8 FP8 checkpoints. To enable FP8 parameter storage, submit from one cluster node:

```bash
PARAM_STORAGE=fp8 bash examples/models/qwen3.8-flash-next/scripts/run-qwen38-flash-next-fp8-32xgpu.sh
```

This mode requires `PRECISION=mxfp8`. The launcher enables `--fp8-param-gather` and `--reuse-grad-buf-for-mxfp8-param-ag`, and disables overlapping parameter gather. Parameter aggregation completes after the optimizer groups update, before reused gradient buffers are cleared. The default experiment name gains `-fp8params`; keep explicitly supplied names distinct when comparing storage modes.

`MODEL_DIR` can point to the BF16 checkpoint or the Qwen3.8 FP8 checkpoint with E4M3 expert weights, 128×128 `weight_scale_inv` blocks, and scalar `weight_scale` for the sharded PLE table. For the FP8 source, Bridge computes `float32(weight) * float32(scale)` with the original scales. It preserves these FP32 products through TP mapping and captures the local shards on CPU for optimizer initialization, before copying into the model's chosen storage. Missing, malformed, nonfinite, or nonpositive scales cause an error. An FP8 source also initializes masters this way when `PARAM_STORAGE=bf16`, allowing a BF16 reference run from the same source.

The importer detects backbone and MTP expert layouts independently. It accepts packed BF16 experts and per-expert FP8 weights; mixing both layouts within the MTP checkpoint namespace is rejected.

For example, after setting the data, checkpoint-output and cluster variables above:

```bash
export MODEL_DIR=/models/Qwen3.8-Flash-Next-FP8
export PARAM_STORAGE=fp8
DRY_RUN=1 bash examples/models/qwen3.8-flash-next/scripts/run-qwen38-flash-next-fp8-32xgpu.sh
```

Remove `DRY_RUN=1` when ready to submit. The training recipe remains `PRECISION=mxfp8`: TE generates its own MXFP8 rowwise/columnwise representations for the selected backbone experts. It does not reuse the source checkpoint's 128×128 representation directly. PLE and MTP weights are dequantized on import and remain trainable at their existing compute precision; the vision branch retains its original precision. Dequantization recovers the values represented by the FP8 checkpoint, not the BF16 values lost during its original quantization.

FP8-source training requires Megatron's distributed optimizer with FP32 masters, without optimizer CPU offload or Megatron FSDP. For a pure BF16 reference (`PRECISION=bf16 PARAM_STORAGE=bf16`), the recipe disables the precision-aware optimizer so MCore consumes the captured initial values. Unsupported optimizer configurations are rejected before weight import.

The PLE loader fills a preallocated rank-local CPU table one shard at a time. FP32 capture of this model's approximately 51.2-billion-element table still requires about 102.4 GB per rank at TP2 (51.2 GB at TP4), in addition to other weights and loading buffers. Native resume restores optimizer state and rebuilds both MXFP8 layouts from the masters without repeating the HF import. This importer is specific to the source layouts above; native training checkpoints are not physical FP8 inference exports.

MXFP8 keeps separate rowwise and columnwise FP8 buffers plus scales. The current MCore path also uses temporary BF16 parameter-gather buffers that share gradient storage. Therefore, FP8 parameter storage does not mean one byte per parameter overall or FP8-only communication. FP32 masters and Adam moments remain necessary.

Do not combine this precision policy with TE operation fusion or a separate TE precision configuration file. FP8 parameter storage currently requires individual expert weights and synchronous parameter gather; these constraints are checked by the model integration.

## YAML mixtures and per-dataset loss

Megatron generative SFT/CPT accepts a YAML mixture through `--prompt-data`. Sources share the same sample field configuration, including `--input-key` and `--label-key`:

```yaml
datasets:
  general:
    path: /data/general.jsonl
    weight: 0.7
  code:
    path: /data/code.parquet
    weight: 0.3
```

YAML mixtures automatically enable per-source training metrics, without an extra flag. Each optimizer step reports:

- `train/dataset/general/loss`: summed supervised-token NLL divided by the source's effective supervised-token count.
- `train/dataset/general/tokens`: effective tokens contributing to the main language-model objective in the current step, summed across ranks rather than cumulative.
- `train/dataset/general/samples`: accepted samples, including fully masked rows and excluding dummy microbatches used for alignment.
- `train/dataset/general/token_fraction` and `sample_fraction`: this source's share of the step's actual tokens and samples after filtering.

Other sources use the same suffixes. Source names are URL percent-encoded: `code/python` becomes `code%2Fpython`. Statistics are summed across microbatches, DP and CP before source-specific normalization. Sources without supervised tokens report counts but omit undefined loss. Source loss is an additive monitoring metric only: ordinary, chunked and fused-head paths reuse detached token losses, without contributing to backpropagation, optimizer updates or subsequent training decisions. The original aggregate `train/loss` retains its configured normalization, so it need not equal the token-weighted average of source losses.

Mixture weights allocate sample quotas over a complete logical epoch, rather than fixed proportions within every step. Filtering can change the accepted proportions; inspect source sample and token counts. These metrics cover the main language-model training loss, exclude MTP auxiliary loss, and leave evaluation metrics unchanged. FSDP, sequence classification, DPO/RM and custom datasets are outside this source-metric scope. Keep the YAML and data snapshot unchanged when resuming.

With `--use-clearml --use-metrics-service`, ClearML uses the single SDK title `train`: the aggregate loss has series `loss`, and each dataset has series `loss/<name>` and `tokens/<name>`. The token series shows the current step's effective supervised-token count, including zero for a source with no supervised tokens. In the task-list Scalars comparison view, expand `train` to see a separate plot named after each series, alongside the existing training plots. Per-source sample counts and fractions remain in the canonical training metrics without additional ClearML plots. CPT uses the same mapping. Historical tasks retain previously reported titles; start a new task to use this layout.

### Group a mixed file by row metadata

Megatron generative SFT/CPT can group rows by metadata without splitting domains into YAML sources:

```json
{"messages": [{"role": "user", "content": "Question"}, {"role": "assistant", "content": "Answer"}], "metadata": {"domain": "math", "channel": "think"}}
```

Keep `--metadata-key metadata` and pass a YAML file with `--custom-config-path metrics.yaml`. Add this entry to that file so the producer and every training rank share the same task configuration:

```yaml
sft_metric_groups:
  fields: [domain, channel]
```

Metadata grouping requires the built-in streaming dataset. Omitting `sft_metric_groups` disables grouping. Listed metadata fields are independent grouping dimensions, without an automatic domain × channel cross product. Use `fields: [domain]` to group only by domain. Values must be nonempty strings. Missing or null labels omit that group contribution without filtering the training sample. Labels apply to the whole sample: `channel=think` does not select reasoning tokens within a sample.

For top-level or nested fields, numeric ID mapping, or derived labels, use an optional extractor instead of rewriting the data:

```yaml
sft_metric_groups:
  extractor: my_project.metrics.extract_groups
```

The function receives the raw row and returns `dict[str, str]`; `{}` means no labels for that sample. It is loaded once in the training producer and is never called for eval rows. If `fields` is also provided, it selects keys from the extractor's result. Without an extractor, `fields` selects keys from the configured metadata object. There is no environment-variable switch.

Canonical metrics use `train/group/domain/math/loss`, `tokens` and `samples`. ClearML keeps title `train`, with series `loss/domain/math` and `tokens/domain/math`; channel uses the same layout. Loss is supervised-token NLL sum divided by effective token count; tokens are global counts for the current optimizer step, not cumulative. Groups already seen in this process report zero tokens when absent from later steps and omit undefined loss. A resumed process rebuilds this set as labels reappear.

Metadata and YAML-source diagnostics can coexist. Both reuse detached main-language-model token losses, without changing sampling, aggregate loss, gradients, MTP or evaluation metrics. Once per step, the static DP+CP group exchanges only new metric keys before reducing statistics, so disjoint labels across microbatches and ranks are aligned. Runs without this configuration retain the existing reduction path. Both independent eval data and held-out eval rows skip group extraction and validation.

## Data Preparation

The SFT scripts default to `DATA_DIR=${SCRIPT_DIR}/data` unless you override `DATA_DIR`. For reusable jobs, put datasets on persistent storage and export `DATA_DIR` explicitly.

```bash
cd /root/Relax
export DATA_DIR=/root
mkdir -p "${DATA_DIR}/sft/data"
```

### Math: OpenMathReasoning-mini

The math scripts expect this exact file:

```text
${DATA_DIR}/sft/data/OpenMathReasoning-mini/data/cot-00000-of-00001.parquet
```

Download it from [unsloth/OpenMathReasoning-mini](https://huggingface.co/datasets/unsloth/OpenMathReasoning-mini):

```bash
hf download --repo-type dataset unsloth/OpenMathReasoning-mini \
  data/cot-00000-of-00001.parquet \
  --local-dir "${DATA_DIR}/sft/data/OpenMathReasoning-mini"
```

The current math scripts configure:

```bash
--prompt-data "${DATA_DIR}/sft/data/OpenMathReasoning-mini/data/cot-00000-of-00001.parquet"
--input-key problem
--label-key generated_solution
```

With `--label-key` set, each row must contain a prompt string under `problem` and a target response under `generated_solution`. Relax builds a user message from `problem` and appends an assistant message from `generated_solution`.

Minimal row shape:

```json
{
  "problem": "Find the value of x.",
  "generated_solution": "We solve the equation step by step..."
}
```

### Pokemon: pokemon-gpt4o-captions

The Pokemon scripts expect these files:

```text
${DATA_DIR}/sft/data/pokemon-gpt4o-captions/pokemon_gpt4o_en.parquet
${DATA_DIR}/sft/data/pokemon-gpt4o-captions/pokemon_gpt4o_zh.parquet
```

Download them from [llamafactory/pokemon-gpt4o-captions](https://huggingface.co/datasets/llamafactory/pokemon-gpt4o-captions):

```bash
hf download --repo-type dataset llamafactory/pokemon-gpt4o-captions \
  pokemon_gpt4o_en.parquet pokemon_gpt4o_zh.parquet \
  --local-dir "${DATA_DIR}/sft/data/pokemon-gpt4o-captions"
```

The current Pokemon scripts build a list-valued `PROMPT_DATA` from both files:

```bash
TRAIN_FILES=(
    "'${DATA_DIR}/sft/data/pokemon-gpt4o-captions/pokemon_gpt4o_en.parquet'"
    "'${DATA_DIR}/sft/data/pokemon-gpt4o-captions/pokemon_gpt4o_zh.parquet'"
)
PROMPT_DATA="[$(IFS=,; echo "${TRAIN_FILES[*]}")]"
```

They then configure:

```bash
--prompt-data "${PROMPT_DATA}"
--input-key conversations
--multimodal-keys '{"image":"images"}'
--conversation-key-map '{"from":"role","value":"content","human":"user","gpt":"assistant"}'
```

Because `--label-key` is not set, `conversations` must be a complete message list. The `--conversation-key-map` rewrites ShareGPT-style message fields and role values into the OpenAI-style `{role, content}` format expected by SFT. The `--multimodal-keys` mapping tells Relax to load image paths from the row's `images` column. The text should contain an `<image>` placeholder for each image item.

Minimal row shape:

```json
{
  "conversations": [
    {"from": "human", "value": "Identify the object of this image.<image>"},
    {"from": "gpt", "value": "A round, pink Pokemon with a gentle expression."}
  ],
  "images": ["/path/to/pokemon.png"]
}
```

### Verify Data Files

Run this before launching to catch missing files or wrong columns:

```bash
python - <<'PY'
from pathlib import Path
import pyarrow.parquet as pq

checks = {
    "math": (
        Path("/root/sft/data/OpenMathReasoning-mini/data/cot-00000-of-00001.parquet"),
        {"problem", "generated_solution"},
    ),
    "pokemon_en": (
        Path("/root/sft/data/pokemon-gpt4o-captions/pokemon_gpt4o_en.parquet"),
        {"conversations", "images"},
    ),
    "pokemon_zh": (
        Path("/root/sft/data/pokemon-gpt4o-captions/pokemon_gpt4o_zh.parquet"),
        {"conversations", "images"},
    ),
}

for name, (path, required) in checks.items():
    if not path.exists():
        print(f"{name}: missing {path}")
        continue
    names = set(pq.ParquetFile(path).schema_arrow.names)
    missing = required - names
    print(f"{name}: rows={pq.ParquetFile(path).metadata.num_rows}, missing={sorted(missing)}")
PY
```

Change `/root` in the check if you used a different `DATA_DIR`.

## Model Preparation

Download model weights to persistent storage. The math and Pokemon scripts read model paths from `MODEL_DIR` rather than from `EXP_DIR`, so set `MODEL_DIR` explicitly for these scripts.

```bash
# Math script: run-qwen3.5-9B-math-8xgpu.sh
hf download Qwen/Qwen3.5-9B --local-dir /root/Qwen3.5-9B

# Pokemon scripts: run-qwen3-vl-4B-pokemon-*.sh
hf download Qwen/Qwen3-VL-4B-Instruct --local-dir /root/Qwen3-VL-4B-Instruct
```

For the MTP script, the default convention is `EXP_DIR=/root`, then `MODEL_DIR=${EXP_DIR}` and `DATA_DIR=${EXP_DIR}` unless you override them.

## Sequence Classification SFT

Sequence-classification SFT trains a native `K`-logit classification head instead of generating label text. The example supports three objective shapes:

| Task | Input label | Output and loss |
| --- | --- | --- |
| Single-label binary classification | Integer `0` or `1` | 2 logits with CrossEntropy |
| Single-label multiclass classification | Integer in `[0, K)` | `K` logits with CrossEntropy |
| Multilabel classification | List of class indices, such as `[0, 2, 5]` | `K` logits with BCEWithLogits |

The classification threshold is used only to turn multilabel probabilities into discrete eval or inference predictions. It is not used to compute the training or eval loss.

### 1. Configure Paths

Run the following commands from the Relax repository root. The scripts expect the Qwen3.5 model directories directly under `MODEL_DIR` and write prepared datasets under `${DATA_DIR}/sft/seq_cls`.

```bash
export DATA_DIR=/path/to/relax-workspace
export EXP_DIR=/path/to/relax-workspace/exp
export MODEL_DIR=/path/to/relax-workspace/models
```

For the 9B script, place the original Hugging Face model at `${MODEL_DIR}/Qwen3.5-9B`. The 35B-A3B LoRA script uses `${MODEL_DIR}/Qwen3.5-35B-A3B`.

### 2. Prepare Datasets

The data preparation tool converts pinned revisions of SST-2, AG News, and the simplified GoEmotions dataset into the JSONL format consumed by the training scripts:

```bash
python examples/seq_cls_sft/tools/prepare_classification_sft_data.py \
  --dataset all \
  --subset full \
  --global-batch-size 64 \
  --output-dir "${DATA_DIR}/sft/seq_cls"
```

Use `--dataset sst2`, `--dataset ag_news`, or `--dataset go_emotions` to prepare only one task. The launch scripts default to the `full` subset; `DATA_SUBSET=smoke` and `DATA_SUBSET=extended` select the smaller deterministic subsets produced by the same tool.

Custom single-label rows use an integer `label`:

```json
{"messages": [{"role": "user", "content": "This movie is excellent."}], "label": 1}
```

Custom multilabel rows use a list of class indices:

```json
{"messages": [{"role": "user", "content": "I feel relieved and excited."}], "label": [4, 17]}
```

Set `TRAIN_DATA` and `EVAL_DATA` to use custom JSONL files. For a custom label space, also set `NUM_LABELS` and `PROBLEM_TYPE` to `single_label_classification` or `multi_label_classification`.

### 3. Launch Training

The Qwen3.5-9B full-parameter script defaults to SST-2. Select AG News or GoEmotions with `CLASSIFICATION_DATASET`:

```bash
bash examples/seq_cls_sft/run-qwen3.5-9B-classification-sft-8xgpu.sh

CLASSIFICATION_DATASET=ag_news \
  bash examples/seq_cls_sft/run-qwen3.5-9B-classification-sft-8xgpu.sh

CLASSIFICATION_DATASET=go_emotions \
  bash examples/seq_cls_sft/run-qwen3.5-9B-classification-sft-8xgpu.sh
```

The Qwen3.5-35B-A3B LoRA script defaults to GoEmotions:

```bash
bash examples/seq_cls_sft/run-qwen3.5-35B-A3B-classification-lora-sft-8xgpu.sh
```

Both scripts use dynamic batching and eight training GPUs, train for 10 epochs by default, and save a Megatron native checkpoint every 100 steps. Single-label eval reports loss and accuracy. Multilabel eval reports loss, micro precision, micro recall, micro F1, and subset accuracy.

::: warning Current Scope
Sequence-classification SFT currently supports text-only synchronous SFT. It does not support fully async, hybrid, SFT generative prediction, MTP, chunked SFT logits, or online `--save-hf`. Export the native checkpoint offline before serving it. The provided SGLang adapter supports tensor parallelism, not pipeline parallelism.
:::

::: tip Complete Export and Serving Workflow
See the [`examples/seq_cls_sft` README](../../../examples/seq_cls_sft/README.md) for every environment override, offline Megatron-to-Hugging-Face export, SGLang startup, and single-label or multilabel request example.
:::

## Configuration Walkthrough

The scripts are organized into argument blocks. Tune by editing the selected script, or by using environment variables where the script already exposes them.

### Paths and Checkpoints

For math and Pokemon scripts:

```bash
export MODEL_DIR=/root
export DATA_DIR=/root
```

The `CKPT_ARGS` block sets:

| Flag | Purpose |
| --- | --- |
| `--hf-checkpoint` | HF checkpoint used for tokenizer, config, and SGLang initialization when predict is enabled. |
| `--ref-load` | Initial reference checkpoint path. |
| `--load` | Training load path. If this is an existing Megatron checkpoint, training resumes from it. Otherwise bridge mode starts from HF weights. |
| `--megatron-to-hf-mode bridge` | Uses Megatron Bridge for HF <-> Megatron conversion. |
| `--save` | Megatron checkpoint output directory. |
| `--save-interval` | Save every N training steps. |
| `--num-epoch` | Number of dataset epochs. Relax resolves the actual training steps from dataset size and global batch size. |

For a fresh run, keep `--load` and `--save` pointing at the same experiment directory as the current scripts do. For resume, keep the same `--save` and make sure it contains a valid checkpoint with `latest_checkpointed_iteration.txt`.

### MTP Arguments

The MTP SFT script enables `--mtp-num-layers ${MTP_NUM_LAYERS:-1}`, `--enable-mtp-training`, and `--mtp-loss-scaling-factor ${MTP_LOSS_SCALING_FACTOR:-0.2}`. Increase `MTP_NUM_LAYERS` only for models/checkpoints with matching MTP layers; tune `MTP_LOSS_SCALING_FACTOR` as an auxiliary-loss weight, starting from `0.2`.

See [MTP Training](./mtp-rl-training.md) for joint training, MTP-only two-stage training, and Pokémon measurements.

### SFT Data Arguments

Required SFT flags:

```bash
--loss-type sft
--prompt-data "${PROMPT_DATA}"
--use-dynamic-batch-size
--max-tokens-per-gpu <tokens>
```

SFT requires dynamic batching. If `--use-dynamic-batch-size` is missing, argument validation fails. If `--balance-data` is not set, SFT validation auto-enables it so the SFT producer and Megatron data path stay consistent.

Use one of two row formats:

| Format | Flags | When to use |
| --- | --- | --- |
| Prompt plus label | `--input-key problem --label-key generated_solution` | Text rows where prompt and supervised answer are separate columns. |
| Full messages | `--input-key conversations` and no `--label-key` | Chat or multimodal rows that already contain user and assistant turns. Add `--conversation-key-map` for ShareGPT-style fields. |

Do not add `--apply-chat-template` for SFT. The SFT dataset renders samples with the tokenizer chat template internally and builds the assistant loss mask from that render.

### Chat Template Compatibility Patches

#### Dispatch and Scope

Before rendering an SFT sample, Relax resolves the effective template from an explicit `chat_template` override or `tokenizer.chat_template`, then runs the static model-specific patch registry. Global `--apply-chat-template-kwargs` are merged with `sample.metadata["apply_chat_template_kwargs"]`; the per-sample values win. Both the tokenized `render_with_loss_mask` path and the multimodal `render_to_text` path use the same result.

Patches are applied per sample and per call. They never mutate `tokenizer.chat_template`. If no patcher recognizes the effective template, the dispatcher is a strict no-op: the original template and explicitly supplied kwargs are forwarded unchanged. Model detection is based on template content rather than checkpoint names.

The generic dispatcher is implemented in [`chat_template_patch.py`](../../../relax/engine/sft/dataset/chat_template_patch.py), while model-specific behavior lives in separate modules such as [`qwen_chat_template_patch.py`](../../../relax/engine/sft/dataset/qwen_chat_template_patch.py).

::: tip Scope
These patches only affect SFT sample rendering. They do not change Rollout, Agentic Session, SGLang, or other inference-side chat-template behavior.
:::

#### Qwen Historical Thinking

Some Qwen templates keep reasoning only for assistant messages after the last ordinary user query. In multi-turn tool data, this can remove `<think>...</think>` from an earlier supervised assistant while leaving its tool call in place. Relax recognizes the exact legacy Qwen3.5 history gate and backports the compatible `preserve_thinking` gate for the current render. Templates that already contain the native gate remain unchanged.

`preserve_thinking` has three states:

| Setting | Behavior |
| --- | --- |
| Omitted or `null` | Default, sample-aware auto mode. Relax sets it to `true` when an assistant before the last ordinary user has `learn=true` and its text contains `</think>`; otherwise Qwen's native behavior is preserved. |
| `true` | Force preservation of historical thinking for the whole sample render. `learn` still controls which rendered tokens receive loss. |
| `false` | Disable auto-preservation and use Qwen's native historical-reasoning compression. Non-reasoning content, including answers and tool calls, is still rendered. |

Assistant messages default to `learn=true` when a full-message SFT row does not provide `learn`. A user message whose complete string content is wrapped in `<tool_response>...</tool_response>` is not treated as a new ordinary user boundary. If auto mode is triggered by one learnable historical assistant, preservation applies to the whole render; messages with `learn=false` may remain as context but still receive no loss.

Because per-sample kwargs take precedence, a sample-level `preserve_thinking: null` overrides a global `false` and re-enters auto mode for that sample.

Use JSON booleans, not strings:

```bash
# Force preservation
--apply-chat-template-kwargs '{"preserve_thinking": true}'

# Disable automatic preservation
--apply-chat-template-kwargs '{"preserve_thinking": false}'

# Re-enable sample-aware auto mode explicitly
--apply-chat-template-kwargs '{"preserve_thinking": null}'
```

::: warning `false` Does Not Disable All Thinking
`preserve_thinking=false` only restores Qwen's native compression for assistant turns before the last ordinary user. Assistant turns in the current tool episode still follow the native Qwen template and may contain an empty `<think>\n\n</think>` wrapper. This setting is unrelated to inference-side `enable_thinking`.

When historical reasoning is compressed, those reasoning tokens are absent from the rendered training sequence and cannot receive loss; the associated answer or tool call remains trainable.
:::

Values other than a JSON boolean or `null`, such as `"false"`, raise `ValueError`. A Qwen-like template with a duplicated, conflicting, or unrecognized history gate raises `RuntimeError` instead of being patched heuristically. The SFT log reports `source=qwen_history_thinking (patched|native)` and the resolved `preserve_thinking` value for verification.

Newer Qwen3.8 templates mark assistant turns with native `{% generation %}` tags. Relax removes them for SFT rendering, so tokens and loss masks match the earlier Qwen3.8 template.

### Evaluation and Predict

**SFT generation scoring, including async judging, requires `--sft-predict-interval N` and a scorer configured through `--custom-rm-path` or `--rm-type`.** The async setting only controls how scoring runs; it does not trigger evaluation by itself. `--eval-interval` only controls loss/PPL evaluation on reference answers and does not call the reward function.

PPL evaluation is controlled by:

```bash
--eval-size 0.01
--eval-interval 10
```

`--eval-size` randomly splits rows from `--prompt-data` once using `--seed`, keeps that eval subset fixed, and removes it from every shuffled training epoch. A value below 1 is a fraction; a value of 1 or higher is an absolute sample count. This is a row-level split; related rows such as multilingual captions for the same image are not grouped automatically. You may use `--eval-prompt-data name path` instead, but in SFT mode do not use `--eval-config`.

Generative prediction is controlled by:

```bash
--sft-predict-interval 10
--eval-temperature 0.0
--eval-max-response-len 10240
```

When `--sft-predict-interval` is set, Relax spins up the Rollout role automatically, and predictions are written under:

```text
<save>/predict/predictions_step_<train_step>.jsonl
```

Use a longer `--eval-max-response-len` for math reasoning and a shorter value for captioning or image description tasks.

Without a reward configuration, predict only writes the existing `prompt`, `reference`, and `completion` fields. To score generated answers, include the following options in your SFT launch arguments. Also set `--save` and provide exactly one eval source through `--eval-size` or `--eval-prompt-data`:

```bash
--sft-predict-interval 10
--custom-rm-path your_module.reward_func
--eval-reward-key score
```

You may use `--rm-type` instead for a built-in scorer. The reward receives a `Sample` with the generated response, token IDs, reference in `label`, and source metadata, with `evaluation=True`. SFT training still optimizes supervised loss; these rewards are evaluation metrics only. Neither an eval YAML nor a metadata flag is required. Scored SFT predict currently supports one answer per prompt (`--n-samples-per-eval-prompt 1`); a custom group reward receives a singleton prompt group.

Async judge is enabled by default for eligible scorers. A custom scorer opts in as follows; a synchronous `def` still runs in the separate reward worker pool:

```python
def reward_func(args, sample, **kwargs):
    assert kwargs["evaluation"]
    return {"score": score_answer(sample.response, sample.label)}


reward_func.supports_async_eval = True
```

This declaration requires the scorer to depend only on the supplied `Sample` and independent CPU or judge resources. It must return the actual score, and must not depend on live policy engines or a GenRM service that is offloaded for training. Built-in `remote_rm` is eligible automatically; other scorers without this declaration run inline. Use `--disable-eval-async-judge` to force inline scoring.

Weight synchronization and answer generation still block the SFT predict cycle. Only eligible scoring runs in the background while training continues; normal shutdown waits for pending scores and propagates failures. Results are logged as `eval/sft_predict`, at the original completed training step, and saved to `<save>/rollout_result/eval/<train_step>.jsonl`. With `--save-debug-rollout-data`, the existing eval debug dump is also written. `--eval-interval` continues to control the separate loss/PPL evaluation.

### Parallelism and Resources

The script-level `PERF_ARGS` and `--resource` must agree with the cluster size.

Math 8 GPU script:

```bash
--tensor-model-parallel-size 4
--pipeline-model-parallel-size 2
--context-parallel-size 1
--resource '{"sft": [1, 0], "actor": [1, 8], "rollout": [1, 8]}'
```

Pokemon 8 GPU script:

```bash
--tensor-model-parallel-size 2
--pipeline-model-parallel-size 1
--context-parallel-size 1
--num-data-storage-units 8
--resource '{"sft": [1, 0], "actor": [1, 8], "rollout": [1, 8]}'
```

Pokemon 1 GPU script:

```bash
--tensor-model-parallel-size 1
--pipeline-model-parallel-size 1
--optimizer-cpu-offload
--overlap-cpu-optimizer-d2h-h2d
--use-precision-aware-optimizer
--resource '{"sft": [1, 0], "actor": [1, 1], "rollout": [1, 1]}'
```

`"sft": [1, 0]` means the SFT producer is CPU-only. The Actor owns training GPUs. Rollout GPUs are needed when periodic predict is enabled.

### Sharded SFT Producers

`RELAX_SFT_TQ_SHARDS` is an experimental throughput knob for SFT async prepacking. It splits each global SFT batch across multiple TransferQueue partitions. Configure it in the Ray runtime environment:

```yaml
# configs/env.yaml
env_vars:
  RELAX_SFT_TQ_SHARDS: "2"
```

Configure the in-flight step budget in the training arguments:

```bash
--sft-max-in-flight-steps 4
```

Megatron SFT automatically enables per-rank fetch. With at least two in-flight steps, NCCL, THD, PP=1, CP=1, no VPP, no dynamic CP, and no routing/indexer replay, async prepacking is selected automatically. Image data takes the image-prefetch path; other unsupported configurations use raw prefetch. A single-step budget remains synchronous. `--sft-max-in-flight-steps 4` is only a budget example; the environment variable takes effect only when async prepacking is selected.

For `N` shards, both `--global-batch-size` and the per-DP-rank local batch (`global_batch_size / data_parallel_size`) must be divisible by `N`. For example, with global batch size 32 and DP size 8, the local batch is 4, so 2 or 4 shards are valid but 3 is not.

When the remote path is eligible, `N` shards launch `N` Ray producer actors for train batches. Eval can be enabled at the same time: train shards are produced remotely, while the coordinator renders the eval split or eval prompt data and pushes the usual `sft_eval_<step>_n<N>_<i>` partitions at eval intervals. Some configurations, including sequence classification, custom datasets (`--custom-dataset-class` / `--custom-dataset-class-path`), and skip-capable sample filtering, use one local producer that still writes `N` partitions. Therefore, `RELAX_SFT_TQ_SHARDS=2` does not always mean two producer actors. Confirm the remote path from this log:

```text
SFT remote shard producer enabled: ... shards=2 ...
```

When using `--eval-size`, every remote train producer applies the same seed-based held-out split so train and eval rows do not overlap. When launching Python directly, `export RELAX_SFT_TQ_SHARDS=2` is also supported. For a Ray Job, putting the value in `configs/env.yaml` ensures that producers and consumers receive the same value. See [Sharded TransferQueue Producers](./configuration.md#sharded-transferqueue-producers) for partition naming, fallback conditions, and worker allocation.

## Launch

### Single Node

Use the script directly. It sources `local.sh`, starts a local Ray head node, and submits the job:

```bash
cd /root/Relax
export MODEL_DIR=/root
export DATA_DIR=/root

bash scripts/training/sft/run-qwen3.5-9B-math-8xgpu.sh
bash scripts/training/sft/run-qwen3-vl-4B-pokemon-8xgpu.sh
```

For the 1 GPU Pokemon script:

```bash
cd /root/Relax
export MODEL_DIR=/root
export DATA_DIR=/root
export CUDA_VISIBLE_DEVICES=0
export NUM_GPUS=1

bash scripts/training/sft/run-qwen3-vl-4B-pokemon-1xgpu.sh
```

### Existing Ray Cluster

If a Ray cluster is already running, use [`scripts/entrypoint/ray-job.sh`](../../../scripts/entrypoint/ray-job.sh). It prepares the runtime environment, avoids stopping Ray, and then delegates to the run script:

```bash
cd /root/Relax
export MODEL_DIR=/root
export DATA_DIR=/root
export RAY_ADDRESS=http://127.0.0.1:8265

bash scripts/entrypoint/ray-job.sh scripts/training/sft/run-qwen3-vl-4B-pokemon-8xgpu.sh
```

### Multi-Node

Use [`scripts/entrypoint/spmd-multinode.sh`](../../../scripts/entrypoint/spmd-multinode.sh). Required environment variables are `MASTER_ADDR`, `POD_NAME`, `HOST_IP`, and `WORLD_SIZE`; `NUM_GPUS` defaults to 8 per node.

```bash
cd /root/Relax
export MODEL_DIR=/root
export DATA_DIR=/root
export WORLD_SIZE=2
export NUM_GPUS=8

bash scripts/entrypoint/spmd-multinode.sh \
  scripts/training/sft/run-qwen3.5-35B-A3B-mtp-sft-16xgpu.sh
```

## Tuning Workflow

Tune in this order so each change has a clear purpose.

### 1. Fit in Memory

If the job OOMs during training:

| Knob | Direction | Effect |
| --- | --- | --- |
| `--max-tokens-per-gpu` | Decrease | Lowers dynamic micro-batch token capacity. This is the first SFT memory knob. |
| `--global-batch-size` | Decrease | Reduces samples per optimizer update, but changes optimization dynamics. |
| `--recompute-num-layers` | Increase | Saves activation memory at the cost of compute. |
| `--optimizer-cpu-offload` | Enable | Saves GPU memory, useful for 1 GPU or tight VL runs. |
| `--sft-oversize-strategy skip` | Enable carefully | Drops samples longer than `max_tokens_per_gpu * context_parallel_size`. |

For context parallelism, capacity is `--max-tokens-per-gpu * --context-parallel-size`. Increase CP only when the model and Megatron configuration support it.

### 2. Improve Throughput

If GPUs wait on SFT data:

| Knob | Direction | Effect |
| --- | --- | --- |
| `--sft-prefetch-buffer-size` | Increase from 256 | Keeps more rendered samples ready. |
| `--sft-prefetch-num-workers` | Increase | Improves image decode and multimodal I/O parallelism. |
| `--sft-prefetch-chunk-size` | Increase | Dispatches larger prefetch chunks, with higher memory pressure. |
| per-rank fetch | Automatic for Megatron SFT | Lets TP/PP ranks pull from TransferQueue directly. Pair with enough `--num-data-storage-units`. |
| `--max-staleness` | Increase for I/O-heavy SFT | Lets the producer run ahead. The Pokemon 8 GPU script uses `--max-staleness 4`. |
| `RELAX_SFT_TQ_SHARDS` | Start from 2 | Parallelizes eligible async-prepack producers. Increase only when data preparation is the bottleneck and batch divisibility constraints are met. |

For text-only math, prefetch usually matters less than sequence length and model parallelism. For Pokemon, image loading and processor work are common bottlenecks.

### 3. Preserve Quality

Start with the script defaults, then change one optimization knob at a time:

| Knob | Math default | Pokemon 8 GPU default | Notes |
| --- | --- | --- | --- |
| `--lr` | `1e-5` | `1e-5` | Lower it if eval loss rises quickly or resume from a strong checkpoint. |
| `--lr-decay-style` | `cosine` | `cosine` | The 1 GPU Pokemon script uses `constant` with `3e-5`, which is more aggressive. |
| `--weight-decay` | `0.1` | `0.1` | Keep stable unless you are doing a controlled sweep. |
| `--clip-grad` | `1.0` | `1.0` | Lower only if gradients spike. |
| `--num-epoch` | `10` | `10` | Reduce for smoke tests or increase only with eval monitoring. |

### 4. Control Evaluation Cost

| Knob | Direction | Effect |
| --- | --- | --- |
| `--eval-size` | Lower | Less held-out data and cheaper PPL eval. |
| `--eval-interval` | Increase | Fewer eval rounds. |
| `--sft-predict-interval` | Increase or disable | Reduces SGLang predict overhead. |
| `--eval-max-response-len` | Lower | Caps generation cost for predict. |

For fast bring-up, disable predict by commenting out `PREDICT_ARGS` and use a small `--eval-size`. Re-enable predict once the training loop is stable.

## Troubleshooting

### `--loss-type sft requires --use-dynamic-batch-size`

SFT intentionally rejects static micro-batching. Add `--use-dynamic-batch-size` and set `--max-tokens-per-gpu`.

### `Under --loss-type sft with --eval-interval set...`

`--eval-interval` requires exactly one eval source: either `--eval-size` or `--eval-prompt-data name path`. Do not set both.

### `SFT row missing prompt key`

The value of `--input-key` does not match the dataset column. Math uses `problem`; Pokemon uses `conversations`.

### `--label-key is not set ... expects ... messages list`

You passed a string prompt without `--label-key`. Either add `--label-key` for prompt-plus-label rows, or convert the row to a full message list.

### Multimodal Placeholder Mismatch

For image SFT, each image referenced by `--multimodal-keys '{"image":"images"}'` must have a matching `<image>` placeholder in the conversation content. Extra images or missing placeholders cause data processing errors.

### Predict Does Not Write Files

Check that `--sft-predict-interval` is set, `--save` is set, and an eval source exists. Prediction files are written under `<save>/predict/`.

## Extending Chat Template Patches

Add compatibility for another model family through a dedicated pure-function patcher. Keep model knowledge out of [`chat_template.py`](../../../relax/engine/sft/dataset/chat_template.py); create the new module beside the existing [`qwen_chat_template_patch.py`](../../../relax/engine/sft/dataset/qwen_chat_template_patch.py).

### Patcher Contract

Use the `TemplatePatcher` signature from [`chat_template_patch.py`](../../../relax/engine/sft/dataset/chat_template_patch.py):

The private `_matches_exact_foo_template` and `_patch_exact_foo_template` names below are placeholders. Implement the corresponding model-specific recognition and exact replacement helpers in the new module.

```python
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from collections.abc import Mapping
from typing import Any

from relax.engine.sft.dataset.chat_template_patch import TemplatePatchResult
from relax.engine.sft.dataset.sample import CanonicalSample


def try_patch_foo_chat_template(
    sample: CanonicalSample,
    template: str | None,
    kwargs: Mapping[str, Any],
) -> TemplatePatchResult | None:
    if not isinstance(template, str):
        return None

    # Match exact, model-specific legacy or native template fragments.
    if not _matches_exact_foo_template(template):
        return None

    resolved_kwargs = dict(kwargs)
    patched_template = _patch_exact_foo_template(template)
    return TemplatePatchResult(
        template=patched_template,
        kwargs=resolved_kwargs,
        patch_name="foo_history_compatibility",
        changed=patched_template != template,
    )
```

Follow these rules:

1. Return `None` for every unrelated template. Use narrow, stable template signatures rather than model paths or tokenizer class names.
2. Recognize both the legacy template that needs a patch and the already-fixed native template so repeated rendering is idempotent.
3. If a template resembles the supported family but its critical fragment has drifted, fail with a clear error instead of guessing a replacement.
4. Copy `kwargs` before changing them. Do not mutate the sample, tokenizer, input mapping, or global state.
5. Return the effective template and kwargs. When the template changes, the dispatcher injects it as a per-call `chat_template` kwarg and keeps the template/kwargs pair consistent.

### Registration

Import the patcher in [`chat_template.py`](../../../relax/engine/sft/dataset/chat_template.py) and append it to the static registry:

```python
_CHAT_TEMPLATE_PATCHERS = (
    try_patch_qwen_chat_template,
    try_patch_foo_chat_template,
)
```

Patch signatures must be mutually exclusive. The dispatcher evaluates all registered patchers and raises `RuntimeError` if more than one matches; registration order is not a priority mechanism.

### Tests

Follow [`test_qwen_chat_template_patch.py`](../../../tests/cpu/engine/sft/dataset/test_qwen_chat_template_patch.py) and cover at least:

1. Unrelated-template strict no-op behavior.
2. Correct legacy-template patching and native-template idempotence.
3. Fail-fast behavior for drifted, duplicated, or conflicting signatures.
4. Explicit kwargs and default policy behavior without mutating the input mapping.
5. Consistent behavior through both `render_with_loss_mask` and `render_to_text`.
6. Preservation of the bound `tokenizer.chat_template`.
7. No overlapping match with existing patchers.

## Next Steps

- Follow the complete [sequence-classification SFT example](../../../examples/seq_cls_sft/README.md) for checkpoint export and SGLang serving.
- Read [Configuration Reference](./configuration.md) for the full SFT parameter table.
- Read [Performance Tuning](./performance-tuning.md) for broader throughput tuning.
- Read [OOM Troubleshooting](./oom-troubleshooting.md) if the job fails during model load or training.


### Gemma4 tool-call trajectories

OpenAI tool messages retain `tool_call_id` and `name`; a missing tool name is resolved from the corresponding call ID. Assistant tool calls may omit `content` or set it to `null`. Function arguments encoded as JSON objects are decoded without modifying the source row. An optional row-level `message_loss_mask` selects supervised messages with one `0` or `1` per input message.

Gemma4 template patches are opt-in environment variables and must be propagated to the training workers:

- `GEMMA4_SFT_TOOL_TURN_BOUNDARY=1` adds a supervised end-of-turn after a tool-call batch. Embedded tool responses remain context-only. The fallback loss mask supports all assistant messages or only the final assistant answer; other supervision selections fail explicitly.
- `GEMMA4_SFT_THINKING=1` inserts an empty thought scaffold at each new model turn without enabling the separate system thinking prefix.
- `GEMMA4_SFT_MS_SWIFT_COMPAT=1` omits tool correlation fields from template inputs for explicit ms-swift compatibility.

When using these template patches with HF export, pass `--save-hf-post-hook-path scripts.tools.gemma4_chat_template_hook.patch_gemma4_chat_template`. Keep the same environment flags enabled during export so `chat_template.jinja` preserves the training-time boundaries for serving. The exported template also retains the ms-swift correlation-field filter, so a reloaded tokenizer applies it without Relax preprocessing or environment variables. This hook only patches the template; the existing exporter handles vision weights.


### Gemma4 31B text SFT at 64K

The opt-in `RELAX_GEMMA4_FORCE_FLEX_GLOBAL=1` worker environment variable selects chunked FlexAttention for Gemma4 global layers. Sliding-window layers continue to use FlashAttention; leaving the flag unset keeps the existing SDPA global path. Packed samples are handled independently. FlexAttention training requires zero attention dropout and currently supports CP1 only.

The text launcher defaults to TP8/PP1/CP1, 65,536 tokens, chunked logits with per-chunk loss recomputation, full activation recomputation, and optimizer CPU offload. Two equal 8-GPU nodes can use TP8/DP2 by setting `NUM_NODES=2 GPUS_PER_NODE=8`. Tied embeddings require gradient overlap to remain disabled. The default profile selects text conversion; use the separate image profile below for image inputs.

```bash
RAY_NO_WAIT=1 CKPT=/path/to/gemma4 PROMPT_DATA=/path/to/messages.jsonl \
  bash scripts/entrypoint/ray-job.sh \
    scripts/training/sft/run-gemma4-31B-sft-64k-8xgpu.sh
```

`run-gemma4-31B-multiturn-flex64k.sh` reuses that launcher with messages input and nonblocking submission. Both profiles default to `GEMMA4_SFT_THINKING=0`, enable tool-turn boundaries, and export the matching template using the Gemma4 post-hook. `DISABLE_CHECKPOINT_SAVE=1` disables model saves; `OPTIMIZER_CPU_OFFLOAD=0` disables CPU offload. Oversized samples are skipped by default (`SFT_OVERSIZE_STRATEGY=skip`).

The Flex path needs a PyTorch runtime with FlexAttention and BlockMask support. Validate CUDA forward/backward agreement, actual 64K peak memory, and training stability on the target runtime before production use; CPU reference checks do not establish full-model GPU numerical equivalence.

### Gemma4 31B packed image SFT

The dense 31B image profile selects `GEMMA4_SFT_CONVERSION_MODE=vl` and reuses the text profile's TP8/PP1/CP1 settings, chunked loss and template-only export hook. Vision and projection weights use the existing checkpoint/export path. Supply a checkpoint containing the vision tower and projector weights, and JSONL rows with complete `messages` plus an `images` column; each image needs a matching `<image>` placeholder. Inline `image_url` message parts are also supported.

```bash
RAY_NO_WAIT=1 CKPT=/path/to/gemma4 PROMPT_DATA=/path/to/image-messages.jsonl \
  bash scripts/entrypoint/ray-job.sh \
    scripts/training/sft/run-gemma4-31B-multimodal-flex64k.sh
```

Visual features are inserted before a single sequence-parallel scatter. Processor-added image delimiters and expanded image tokens remain outside the loss. Attention follows [Transformers 5.16 Gemma4 masks](https://github.com/huggingface/transformers/blob/v5.16.0/src/transformers/models/gemma4/modeling_gemma4.py): global layers remain causal; sliding layers use `(causal OR same image) AND sliding window` when `use_bidirectional_attention="vision"`. Packed samples never share attention.

This adapter supports images with CP1 and PP1; audio, video and MoE VL integration are outside this profile. Use the default oversize policy `skip` to retain matching image features and tokens. Full-model CUDA numerical parity, TP8 image training, 64K memory/stability and trained vision-weight export must be validated on the target runtime; CPU adapter tests establish interface and gradient flow only.

### FSDPTurbo Profiling

The FSDPTurbo training backend reads `run.profile` from the YAML file passed to `--turbo-config`. This example profiles only the fifth training step on global rank 0.

```yaml
run:
  profile:
    enabled: true
    ranks: [0]
    wait_steps: 0
    warmup_steps: 0
    active_steps: 1
    repeat: 1
    skip_first: 4
    output_dir: ./profile
    record_shapes: false
    profile_memory: false
    with_stack: false
```

The profiler advances once per completed actor training step, even when a step spans several microbatches. Set `ranks: null` to profile all global ranks or `ranks: []` to profile none. A relative `output_dir` resolves from the training process's working directory. An absolute path must be writable by every selected rank. Enabling `run.profile.enabled` selects the Turbo schedule and disables the legacy `RELAX_PROFILE_MB` microbatch debugging path.

Memory snapshots use the zero-based `rollout_id`. The snapshot window covers training microbatches, the optimizer update, synchronous checkpoint saves and weight synchronization. It ends before evaluation. Errors from background writes after the step returns fall outside this window.

With `--record-memory-history` enabled and `train_overall` in `--profile-target`, the Torch process recorder takes precedence on ranks selected for recording. It disables the Turbo snapshot window on those ranks for the rest of the run. With `--memory-snapshot-num-steps N`, the recorder saves a snapshot at the end of `rollout_id=N-1`. If training resumes past that step, the process recorder stays off and the configured Turbo window still applies. A normal early exit closes the recorder without a scheduled dump. On a training exception, including a DCP save error, the recorder attempts to save a snapshot. If the CUDA OOM callback has already saved one, the recorder keeps it.

For AdamWSwap, set `prefetch_states_at_backward` to a unique module name. If multiple modules match, the actor logs a warning and uses the first match in traversal order. A module that runs late in backward leaves less time for prefetch to overlap with computation.
