---
outline: deep
---

# GenRM Service API

The GenRM (Generative Reward Model) service provides LLM-based response evaluation. It is deployed as a Ray Serve deployment with a FastAPI ingress.

## Overview

| Property | Value |
|----------|-------|
| **Module** | `relax.components.genrm` |
| **Deployment** | `@serve.deployment(logging_config=...)` |
| **Ingress** | FastAPI |

### Architecture

GenRM is a **passive HTTP service**. It runs scoring only in response to incoming `/generate` requests. The service also exposes endpoints for engine discovery and elastic replica management.

The service uses SGLang engines to perform preference evaluation:

1. Receives OpenAI-format chat messages via `/generate`
2. Applies chat template and tokenizes the prompt
3. Sends to SGLang engine with configurable sampling parameters
4. Returns raw model response text

### Colocated Mode

When colocated with the Actor (sharing GPU resources), GenRM supports offload/onload operations:

- **Offload**: Releases GPU memory before Actor training
- **Onload**: Loads model weights back to GPU before rollout

Two colocate sub-modes are auto-detected from the GPU allocation:

- **Split** (`rollout_num_gpus + genrm_num_gpus == actor_total_gpus`): GenRM and Rollout occupy disjoint bundles.
- **Shared** (`rollout_num_gpus == genrm_num_gpus == actor_total_gpus`): GenRM and Rollout occupy the same bundles, splitting each GPU's memory via SGLang `mem_fraction_static`. GenRM reads its `mem_fraction_static` from `--genrm-engine-config`. GenRM never sources weights from the Actor; onload only resumes its KV cache and CUDA graphs.

See [GenRM example](/en/examples/generative-reward-model) for full configuration.

### Multiple Instances (`route_key`)

A single GenRM deployment can host several independent judge models at once (configured via `--genrm-instances`), selected per request via the `route_key` field in the request body. Omitting `route_key` (or running the legacy single-instance `--genrm-model-path` config) routes to the sole `"__default__"` instance. For the config format, per-instance `/health` / `/metrics` detail, and an agentic module-routing example, see [GenRM Example · Multi-Instance GenRM](/en/examples/generative-reward-model#multi-instance-genrm-multiple-judge-models-behind-one-service).

### Elastic Replicas

Enable `--genrm-elastic` in colocate, full-async, or hybrid-async training. The training layout places the initial replicas. Each additional replica loads the same frozen checkpoint in a dedicated Ray placement group. Set `RELAX_ELASTIC_NODE_GROUP` to select the extra QS worker group. For spare GPUs on fixed Ray nodes, use `--no-enable-affinity`.

`num_replicas` on `POST /genrm/scale_out` and `POST /genrm/scale_in` is the target total for the model, including the initial replicas. Use `model_name` to select an instance. Pass `wait: false` to get a request ID and poll the corresponding status endpoint. Duplicate requests reuse the in-flight operation. Scale-out returns `NOOP` at or above the target, and scale-in returns `NOOP` at or below it. Forced scale-in by replica count also interrupts work on any replicas already draining and waits for their resources to be released, even if the live count is already at the target. A conflicting operation returns HTTP 409. Scale-in stops routing new requests to the selected extra replicas, drains their in-flight work, and releases their GPU resources after confirming engine exit. Engine discovery reports the surviving initial replicas as `min_replicas`. Temporarily offloaded replicas still count toward capacity. Failed replicas count again once they recover. When scaling in gracefully by count, GenRM rechecks capacity as requests drain. It keeps healthy extra replicas needed to meet the target and reports `FAILED` if capacity falls below the target.

Use `GET /genrm/scale_out` or `GET /genrm/scale_in` to list requests with optional `model_name` and `status` filters. Cancel one scale-out request through `POST /genrm/scale_out/{request_id}/cancel` or cancel a batch through `POST /genrm/scale_out_cancel` with optional `model_name` and `status_filter`. Use `dry_run: true` to preview a batch cancellation. A request is `REMOVING` during cleanup and `CANCELLED` once its resources have been released.

To remove specific extra replicas, pass the `url` values from `/genrm/engines` as `engine_urls`. A positive `num_replicas` takes precedence. Use `dry_run: true` to see `selected_engines` before scaling in. `force: true` stops admitting new work on the selected replicas and interrupts in-flight scoring before shutdown. Then GenRM releases their GPUs after confirming engine exit. Interrupted ordinary requests receive HTTP 503 and `Retry-After`. Partial scoring can resume from the last received checkpoint. Ordinary requests can also retry after a phase transition or when all replicas are unavailable.

GenRM starts up to two extra replicas of the same model in parallel. Candidates share a placement deadline measured from request acceptance. Each candidate gets up to another `timeout_secs` seconds for startup and health checks once it has GPUs. With `wait: true`, the initial acknowledgment and status polling share a single `timeout_secs` budget. HTTP 504 ends the wait, but the operation may still run. Poll the returned `request_id` for progress. If the acknowledgment has not arrived, `request_id` is `null`. Check the request list for that direction and the current replica count for the model before retrying.

GenRM shares Rollout's `--scale-out-partial-success-policy`. The default `rollback_all` admits the entire batch together and releases all candidates if startup fails. With `keep_partial`, each healthy replica can accept requests as soon as it is ready, and failed candidates can release their GPUs while other replicas are still starting. Partial success returns `PARTIAL`, the current replica count, and failure details. Each new request goes to an available replica with the fewest in-flight requests. Ties rotate in rank order.

Set independent GenRM policies in the YAML passed to `--autoscaler-config`. The top-level `enabled` setting controls the Rollout policy in this example.

```yaml
enabled: false
genrm_autoscalers:
  reward:
    genrm_model: __default__
    min_engines: 1
    max_engines: 2
```

The autoscaler uses the larger of `min_engines` and the surviving initial replica count as the scale-in floor. If an initial replica fails, load can still trigger scale-out up to `max_engines`.

The example publishes status, conditions, and scale history at `/autoscaler-genrm-reward`. Open the terminal monitor with `python -m relax.utils.autoscaler.monitor --url http://localhost:8000/autoscaler-genrm-reward`.

## HTTP Endpoints

<SwaggerUI specUrl="/openapi/genrm.json" />

## Source

- Implementation: [`relax/components/genrm.py`](https://github.com/redai-studio/Relax/blob/main/relax/components/genrm.py)
- Base class: [`relax/components/base.py`](https://github.com/redai-studio/Relax/blob/main/relax/components/base.py)
