# Weight Version Staleness Audit

In asynchronous training, multi-turn agentic generation can span several weight updates, and a finished sample may then wait a long time before training consumes it. The staleness audit separates the two lag sources: the **generation span** (version changes crossed while generating, typically weight releases during tool waits) and the **post-generation lag** (versions aged between generation completion and training consumption), alongside token-weighted lag and version-missing rates. The first release is a bypass audit capability — existing sampling and GRPO group semantics are untouched.

## Data Sources

The audit consumes two streams of the Agentic observability JSONL (directory layout in [Agentic Rollout](./agentic-rollout.md), schema `3.2.0`):

| Stream | Field | Meaning |
|---|---|---|
| `trajectories/*.jsonl` | `lineage[].weight_version_spans` | Per resp node and per backend generate attempt: the committed token interval and the engine's weight version at generation time; `null` when the engine did not report. Coordinates are **node-relative** (each turn starts at 0). |
| `train/*.jsonl` | `samples[].consumed_weight_version` | The actor's weight version (publication ordinal, monotonically increasing per policy) when training actually consumed the sample; `null` when not captured. |
| `train/*.jsonl` | `samples[].loss_mask.ranges` | The loss mask snapshotted when the training input was captured (half-open intervals over the response; input scope — OPSM/TIS can zero more tokens downstream of that snapshot, see the mask note below). Token-weighted metrics count only these tokens. |

The streams join on `sample_export_id`. The audit first shifts every resp node's spans into response coordinates (by the response tokens committed before that node, including the interleaved tool observations), so a span and the loss mask cover the same tokens. Version numbers use whichever sequence generation itself reports: colocate/hybrid modes use `weight_updater.weight_version`; the traditional DCS path uses `DeviceDirectBackend.weight_version` (a sync that only refreshes actor_fwd and publishes nothing to rollout does not advance it, so one real publish never reads as two; in the LoRA adapter mode the adapter payload itself carries no version, so the backend stamps the ordinal on the engines via `/update_weight_version` right after each successful adapter publish — without it generation labels would stay at the first base sync while the counter keeps advancing); managed LoRA publication uses its confirmed publication ordinal — the same source as the Session's `lora_binding.version_id`, where a `capacity_skipped` publication does not advance it. The publisher labels versions from its sync-attempt counter, so a skipped attempt leaves a gap between ids; pass `--lora-artifact-dir` and the audit differences consecutive successful-publication ordinals instead of raw ids (published 0, skipped 1, published 2 is **one** successful release, not two). A version missing from that mapping leaves its age unknown rather than falling back to the gapped id. The same holds when `--lora-artifact-dir` is given but the mapping is missing, empty, corrupt, or unreadable: every age is reported as unknown (with a CLI warning) instead of falling back to raw ids, which would count the holes as releases and inflate the ages.

## Reported Population

Two things must hold before a sample enters the training population.

**It has a train record.** Sessions write trajectories before reward/filtering, and evaluation exports land in the same stream, so exports that were filtered out, evaluation-only, or whose update never reached disk are absent from `train/*.jsonl`. Those exports are listed separately as `unconfirmed` (`unconfirmed_sample_count` plus detail lines tagged `reason=no-train-record`) and never contribute to `sample_count`, lag means, or missing rates.

**Its optimizer step committed.** `train_hooks` writes the train record even when the step's optimizer is skipped or fails, so a record alone only proves the sample was fed to a step. The audit reads `stages/actor_*.jsonl` and reuses `merge_train_updates` to decide `committed` / `failed` / `unknown` from the per-DP outcomes; samples under a non-committed update are listed as `reason=optimizer-not-committed`. The verdict is joined on the record contract's full identity `(run_id, train_generation_id, update_id)` — `update_id` alone repeats across actor-group generations — and the train record must carry both a valid `stage_id` and `dp_rank`, with the `stage_id` equal to the committed boundary of **its own `dp_rank`** within that update (stage ids are per-rank, so a record stamped with another rank's stage, or one missing its stage identity, inherits no verdict), so a superseded attempt cannot inherit a retry's verdict either. The summary's `optimizer_filter_applied` is `false` when the run has no stage stream at all, in which case the filter could not run, every recorded sample is kept, and each `--jsonl` row also carries `optimizer_filter_applied: false` with `optimizer_status: unknown` (unjudged, not judged-failed) — read those numbers with that in mind.

Conversely, a sample with a committed train record whose `consumed_weight_version` is `null` is still confirmed consumption — only its consumption point is unknown, and its lags read as `null`.

## Quick Start

Run offline against a produced observation directory (`<run_dir>` is `<dump_dir>/<run_id>`, the directory holding `trajectories/` and `train/`):

```bash
python -m relax.utils.agentic_obs.version_audit <run_dir> [--session S] [--group G] [--missing-only] [--jsonl]
```

| Flag | Meaning |
|---|---|
| `--session S` | Audit only samples of this `session_id` |
| `--group G` | Audit only samples of this `group_id` |
| `--missing-only` | Report only samples with unknown spans or unknown tokens (including unknown spans among unconfirmed exports) |
| `--jsonl` | Emit one JSON detail row per sample instead of the report |
| `--lora-artifact-dir D` | Managed LoRA publication artifact directory; read `published-ordinals.json` so capacity-skipped attempts are not counted as releases |

The default output is a run-level summary JSON plus per-sample detail lines. `--jsonl` rows carry `confirmed` (in the training population or not), `optimizer_status` (`committed` / `failed` / `unknown`: `failed` when the record matched a failed boundary; `unknown` for exports with no train record or an unmatchable stage identity), and `optimizer_filter_applied` (`true` when the stage stream exists and the filter ran; `false` in the no-stage-stream compatibility mode, where `optimizer_status: unknown` means unjudged).

## Metrics

Let V be the set of known versions among a sample's spans, token counts by **how many span tokens fall inside the loss mask training applied to its input**, and `current` the `consumed_weight_version`:

| Metric | Definition |
|---|---|
| Generation span `generation_span` | `max(V) − min(V)`, known versions only; `null` when none |
| Consumption lag (oldest) `oldest_lag` | `current − min(V)` |
| Consumption lag (newest) `newest_lag` | `current − max(V)` |
| Token-weighted lag `token_weighted_lag` | `Σ((current − v_i) × len_i) / Σ len_i`, known-version spans only, `len_i` the effective token count |
| Run-level token-weighted mean `token_weighted_lag_mean` | Sum every sample's numerator and denominator first, then divide: `Σ lag_token_sum / Σ lag_token_count`. The run is weighted by token, not by averaging the per-sample ratios |
| Newest-segment lag `newest_segment_lag` | Equal to `newest_lag`: the age of the **most recent generation segment** |
| Post-generation lag `post_generation_lag` | `current − completion`, where `completion` is the **confirmed publication ordinal of the same policy read where the completion marker reaches the publication ledger** (`agentic_trace.events.generation_complete_weight_version`; managed LoRA reads the publication ledger's `default_version` at the very start of finalize — the same version-id space the segment labels use, advancing only on publication commits; that read is ordered against every commit on the same actor event loop, with no cross-process clock comparison). `null` when it cannot be obtained (the ordinary paths expose no publication ledger, the query failed or timed out, or observability was off). Releases that landed while the final tool call was still returning are included in the stamp. The boundary is taken where the marker lands on the ledger, which sits after the Session's completion event by one RPC transit; **every release committing between the Session's completion and the status read is folded into the stamp too, so the wait undercounts all of them** — there is no bound of one release. A declared approximation, never substituted with another observation; outputting the exact wait still requires evidence orderable against the Session's completion event itself |
| Engine-default lag `engine_default_lag` | `current − engine_default`, where `engine_default` is the engine default version probed separately at finalize time (`agentic_trace.events.engine_default_weight_version`; the ordinary paths query one rollout worker once, capped at 2s, `null` when bounded or failed; the managed LoRA path does not write this field — its completion stamp already comes from the publication ledger, so no second approximation is needed). **A separate approximation, never the wait**: the probe happens after the completion boundary, so it also swallows releases that landed after termination. Scope: colocate/hybrid stamp the updater version on the engines on every publish, while the traditional DCS adapter mode stamps only after each successful adapter publish — runs predating that stamping keep the engine label at the first base sync, and this field inherits that staleness |
| Effective tokens `effective_token_count` | Span tokens that fall inside the loss mask; `null` when no mask evidence exists. The summary names the scope in `mask_space: "training_input"` |
| Final-objective tokens `final_effective_token_count` | The same span tokens counted under the train record's `final_loss_mask` — the mask the **pg-loss term** actually trained on after every loss-side zeroing downstream of the training-input snapshot (OPSM's whole-sequence zeroing, a rejection-sampling `tis_func`). **Scope: the pg-loss term only** — entropy, KL, and the OPD losses keep the input-mask reducer, so `final_mask_space: "final_pg_loss"` never means "every loss component". `null` per sample when the run could not prove the final mask (older schema, score-centering, or a capture that degraded to unknown under context parallelism); those samples are counted in `final_mask_missing_sample_count` and never fall back to the input mask. The paired columns `final_token_weighted_lag` / `final_token_weighted_lag_mean` / `final_token_missing_rate` / `final_zero_effective_sample_count` restate the token-weighted measures over exactly these tokens, alongside — not instead of — the input-mask block |
| Missing rate (span) | Unknown-version spans / total spans |
| Missing rate (token-weighted) | Unknown-version effective tokens / effective tokens |
| Missing rate (sample) | Samples whose spans are all unknown / total samples |

Reading the numbers:

- **Unknown versions stay explicit**: `null` (engine did not report) and non-numeric version strings are both unknown — never guessed as version 0 or the newest version. Lag means/medians/maxima cover **only samples with known versions**; missing data is quantified separately through the three missing rates.
- **Only trained tokens count**: `--rollout-sample-filter-path` can zero a sample's loss mask while the sample still goes through GRPO group processing, and the train record keeps such rows. Token-weighted lag and token missing rate count only tokens inside the mask; otherwise a zeroed sample would dilute the lag with tokens training never used. Version-level metrics (`oldest_lag` / `newest_lag` / `generation_span`) still cover all known spans.
- **The mask is the input mask, not the final training objective**: the train stream snapshots the mask applied when the inputs were captured. OPSM and Truncated Importance Sampling can still zero tokens downstream of that snapshot, so the input-mask token metrics can over-count what the loss finally trained on. Version-level metrics are unaffected. Where the loss side could prove the final mask, the train record carries `final_loss_mask` and the audit restates the token-weighted measures in its own `final_*` block (scope `final_pg_loss` — the pg-loss term only; entropy and KL keep the input-mask reducer). Unsupported combinations keep the final metrics unknown rather than substituting the input mask, and the replay bundle's `final_loss_masks` payload — see the [trajectory replay guide](trajectory-replay.md) — remains the cross-check for an audit statement about the tokens the loss actually trained on.
- **A missing mask is unknown, not full length**: an older record without `loss_mask` contributes nothing to any token metric — `effective_token_count`, `token_weighted_lag` and `token_missing_rate` read `null`, and the summary counts it in `mask_missing_sample_count`. Counting its spans at full length would report tokens training never used, and an absent mask must never be confused with an all-zero one.
- **Zero-effective samples are separate**: when a sample has a mask that keeps no token (all-zero mask), its `token_weighted_lag` and `token_missing_rate` are `null`, it is counted in the summary's `zero_effective_sample_count`, and it contributes no `lag_token_count`, so it does not move the token-weighted mean.
- **Interpretation**: a large generation span means generation itself crossed several releases (e.g., multiple `update_weights` during tool waits); a large `newest_segment_lag` means the sample waited after its last segment was produced before being consumed.
- **Two wait-related metrics, deliberately separate**: `newest_segment_lag` counts from the newest segment and therefore includes releases that landed while the last tool call was still returning; `post_generation_lag` counts from the confirmed publication read where the completion marker reaches the ledger and covers only the wait itself. With last segment v3, a v4 publish during the final tool return (completion stamp 4) and consumption at v5, the two read 2 and 1. `post_generation_lag` is `null` on the ordinary paths (no publication ledger), on a failed or bounded read, and with observability off — it is never substituted with the segment-based number or with `engine_default_lag`.
- Detail-line token intervals are in response coordinates and compare directly against the training loss mask; `Sample.weight_version_spans` uses the same coordinates.

### Example

An agent generates over several turns while two weight updates land during tool waits (v1 → v3), and training consumes it at `current = v5`: turn 1's 2 tokens come from v1, turn 2's 3 tokens from v3.

```json
{
  "sample_count": 1,
  "lag_sample_count": 1,
  "oldest_lag_mean": 4.0,
  "oldest_lag_median": 4,
  "oldest_lag_max": 4,
  "newest_lag_mean": 2.0,
  "newest_lag_median": 2,
  "newest_lag_max": 2,
  "token_weighted_lag_mean": 2.8,
  "generation_span_mean": 2.0,
  "effective_token_count": 5,
  "mask_missing_sample_count": 0,
  "zero_effective_sample_count": 0,
  "span_missing_rate": 0.0,
  "token_missing_rate": 0.0,
  "sample_missing_rate": 0.0,
  "mask_space": "training_input",
  "final_token_weighted_lag_mean": null,
  "final_effective_token_count": null,
  "final_mask_missing_sample_count": 1,
  "final_zero_effective_sample_count": 0,
  "final_token_missing_rate": null,
  "final_mask_space": "final_pg_loss",
  "unconfirmed_sample_count": 0,
  "optimizer_filter_applied": true
}
```

```text
sample=1001 session=sess-1 turn=1 attempt=0 tokens=[0,2) version=1 age=4
sample=1001 session=sess-1 turn=2 attempt=0 tokens=[2,5) version=3 age=2
```

The generation span is 2 (v1 → v3), the newest-segment age is 2 (v3 → v5), and the token-weighted lag is `(4×2 + 2×3) / 5 = 2.8`. The example has no tool-observation tokens between its two turns, so turn 2 starts at 2; with observations in between, the coordinates shift further by their length. The run shown here carries no loss-side final mask (the example loss applied no downstream zeroing capture), so every `final_*` token metric stays unknown and the sample is counted in `final_mask_missing_sample_count` — never substituted with the input-mask numbers. Backed by the test `tests/cpu/test_weight_version_scenarios.py`.

## Detail-Line Format

```text
sample=<export_id> session=<session_id> turn=<resp node ordinal> attempt=<attempt_seq> tokens=[<start>,<end>) version=<source version|None> age=<age at consumption|None>
sample=<export_id> session=<session_id> unconfirmed=true reason=<no-train-record|optimizer-not-committed> spans=<span count>
```

`age = current − version`, `None` when either side is unknown. Multiple attempts of one turn after abort recovery are distinguished by `attempt`, traceable to the individual generation segment.

## Fault Tolerance

- **Torn tail lines**: the writer contract allows a crashed process to leave a partial final JSON line; the reader skips it with a warning instead of aborting — post-mortem staleness analysis of a crashed run is a primary use case.
- **Corrupt interior lines**: only the file's last non-blank line may be malformed. A record that fails to parse anywhere else — or that parses into something other than a JSON object, such as `null` — means the audit input is damaged; the tool names the file and line and exits with status 1 instead of reporting on truncated data — otherwise lost consumption evidence would be misread as `reason=no-train-record` and quietly shrink the training population.
- **Overflow shards**: `overflow_step_*_dp_*.jsonl` shards written under train-side backpressure are separate updates for the same `(rollout_id, dp_rank)`; they are read in numeric order so the newest consumption stamp wins.
- **Missing masks**: an older record without `loss_mask` is not treated as an all-zero mask, and it is not counted at full span length either — every token metric (`effective_token_count`, `token_weighted_lag`, `token_missing_rate`) reads `null`, and the sample is counted in `mask_missing_sample_count`. Counting its spans at full length would report tokens training never used, and an absent mask must never be confused with an all-zero one.
- **Missing streams**: a non-directory `run_dir` fails fast at the CLI; with no stream files, the missing rates in the summary are `null` (no denominator), never 0.
