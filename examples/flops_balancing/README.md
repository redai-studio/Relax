# FLOPs-aware SFT scheduling

`--flops-microbatch-packing` changes microbatch construction.
`--flops-dp-balancing` changes TransferQueue placement. Both default to off.

See the [reproduction guide](GPU_RUNBOOK.md) for pinned assets and commands, and
[PR #559](https://github.com/redai-studio/Relax/pull/559) for measured results and
numerical limits by revision.

## Supported scope

- Megatron, causal-LM SFT, text-only, dynamic THD packing.
- Qwen3 Dense, Qwen3.5 Dense/MoE and OLMoE text branches, with coefficients frozen once from HF config.
- Ordinary iterators and the existing restricted SFT async-prepack path.
- Static TP/PP/CP; microbatch counts follow existing DP/VPP agreement.
- No dynamic CP, streaming fully-async sampler, MTP, expert token dropping,
  router expert-bias updates, LoRA, language-model parameter freezing or nonzero
  MoE auxiliary/z losses.
- Wholepack is a separate scheduling policy and cannot be combined with either
  FLOPs flag. FLOPs microbatch packing replaces `balanced`; DP-only placement
  may also use the existing `binpack` microbatch strategy.

`SequenceFlopsEstimator.from_config(hf_config).estimate_per_sample(lengths)`
returns raw integer work `a*L + b*L**2`, without time or hardware queries. It
reuses existing accounting approximations. Visual work, padding computation,
recomputation, optimizer time, communication and routing imbalance are unmodeled.

`pack_by_workload(capacity_lengths, costs, max_capacity)` uses first-fit
decreasing as a feasible fallback, then tries workload-first placement. Every
real sample appears once and each group satisfies additive capacity. The result
is heuristic, not optimal. A count below FFD may fail even when a solution exists.
An individual sample exceeding capacity fails FLOPs microbatch planning.
More groups than samples are rejected at this low level; the training planner
splits real groups and adds marked zero-loss dummy execution slots. It accounts
for CP alignment and final TP padding. A token bound does not guarantee GPU memory.

The DP sampler preserves the parent's exact selected global batch, complete
prompt groups, replay/polling caches and checkpoint contract. General parallel
layouts retain equal group counts. Restricted synchronous fixed-window SFT with
TP1/PP1/CP1/EP1/ETP1 permits variable row counts in the Relax sampler without a
TransferQueue patch. If KK exceeds the existing token budget, capacity-aware placement is
tried; infeasible windows retain KK and native multi-microbatch/dummy agreement.
Real lengths and payloads are unchanged.

## Scheduling design

Each sequence receives an estimated compute cost `a*L + b*L**2`. The planner
uses these costs to balance microbatches and DP work, while token lengths remain
the separate capacity constraint. The implementation follows these rules:

1. Cache raw integer coefficients and handle `b == 0` without division.
2. Retain TransferQueue's group, global-batch and replay protocol, placing
   samples across DP before local packing.
3. Check the final capacity: `ceil(sum(lengths)/budget)` is only a lower bound on the bin count. `[6,6,6]` at budget `10` needs three bins, although the lower bound is two.
4. Preserve optimizer-step boundaries and actual VPP grouping. Expand validated
   plans by splitting and mark repeated dummy execution slots.
5. Reject auxiliary-loss modes because masking main loss does not necessarily
   mask independently injected auxiliary gradients.

These rules have CPU regression coverage and the scoped four-GPU evidence linked above.
Untested parallel layouts and the failed native BF16 profile are not claimed as
numerically accepted.

## CPU regression checks

```bash
CUDA_VISIBLE_DEVICES='' python -m pytest \
  tests/cpu/utils/data/test_workload_balancing.py \
  tests/cpu/utils/data/test_flops_schedule.py \
  tests/cpu/utils/data/test_flops_sampler.py \
  tests/cpu/backends/megatron/test_flops_iterator.py \
  tests/cpu/utils/test_flops_counter.py \
  tests/cpu/utils/test_optimizer_step_capture.py \
  tests/cpu/examples/test_flops_validation_tools.py
```

These cover packing and sample boundaries, real TransferQueue replay, production
iterator logic with CPU metadata, actual FP32 AdamW deltas and report rejection
paths. They do not prove Qwen3.5/TP/PP/CP/EP correctness. The opt-in numerical
exporter intentionally synchronizes/writes large files and must be disabled for
timing. Chunked optimizer-state offload and FSDP capture are unsupported.
