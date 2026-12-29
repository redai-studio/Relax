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

For a fixed pool of judges, the GenRM Serve deployment selects an instance by the request body's `route_key`. Each `GenRMManager` owns its engines, memory offload and onload, recovery, shutdown and one SGLang Router. Use the Relax image with the existing `--genrm-model-path` or `--genrm-instances` configuration. The manager starts routing automatically. You can skip the standalone `relay` and `serve` commands below.

For source installations, fixed pools and standalone `serve` require `sglang-router>=0.3.2` to assign new routing keys by load. The Relax image already includes a compatible build.

- `POST /generate` retains its request and response formats. Serve templates and tokenizes text. The engine handles image inputs.
- `POST /v1/chat/completions` accepts non-streaming OpenAI chat requests. Omit `model` or use the selected instance's served name. Use `X-SMG-Routing-Key` for replica affinity.
- Each engine runs one relay on its HTTP head. The native router assigns new keys to a least-loaded engine and attention DP rank. The relay translates the rank into a header for chat. Text generation uses `routed_dp_rank`. The manager keeps the cached HTTP endpoint bound during offload and engine recovery. It returns 503 while forwarding is paused. On recovery it starts a loopback router with a fresh internal key, checks which process owns the listener, and resumes forwarding once all replicas have registered.
- Partial GenRM generates through the same router. Each head receives aborts for the pending request IDs only, so other requests in the pool can continue. The `--genrm-backend rollout` option keeps using the policy service.
- With `--sglang-enable-metrics`, Partial GenRM reports fixed-pool requests under `perf_detail/genrm/router/requests`. Queue and throughput metrics still come from each physical engine. Only elastic leases identify the target engine for `perf_detail/genrm/engine_<i>/requests`.

### Colocated Mode

When colocated with the Actor (sharing GPU resources), GenRM supports offload/onload operations:

- **Offload**: Releases GPU memory before Actor training
- **Onload**: Loads model weights back to GPU before rollout

Two colocate sub-modes are auto-detected from the GPU allocation:

- **Split** (`rollout_num_gpus + genrm_num_gpus == actor_total_gpus`): GenRM and Rollout occupy disjoint bundles.
- **Shared** (`rollout_num_gpus == genrm_num_gpus == actor_total_gpus`): GenRM and Rollout occupy the same bundles, splitting each GPU's memory via SGLang `mem_fraction_static`. GenRM reads its `mem_fraction_static` from `--genrm-engine-config`. GenRM never sources weights from the Actor; onload only resumes its KV cache and CUDA graphs.

See [GenRM example](/en/examples/generative-reward-model) for full configuration.

### Multiple Instances (`route_key`)

A single GenRM deployment can host several independent judge models at once (configured via `--genrm-instances`), selected per request via the `route_key` field in the request body. Omit `route_key` only when a single instance is configured. For the config format, per-instance `/health` / `/metrics` detail, and an agentic module-routing example, see [GenRM Example · Multi-Instance GenRM](/en/examples/generative-reward-model#multi-instance-genrm-multiple-judge-models-behind-one-service).

### Elastic Replicas

With elastic scaling, send text and image requests to `/generate`. The manager leases a replica per request so it can drain in-flight work during scale-in. This mode keeps its own scheduling and does not run the fixed pool router.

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

## Standalone OpenAI routing

For a pool of independently served SGLang judges, `relax.backends.sglang.genrm_router` exposes non-streaming `POST /v1/chat/completions`. This deployment runs separately from Ray Serve. Use the native router in the Relax image or install `sglang-router>=0.3.2` on the gateway. All engines in a pool must serve the same model alias and have the same number of routable data-parallel ranks.

Relays verify the DP width in `/server_info` during registration. Older engines report the routing width in `dp_size`, while SGLang v1 can report it separately in `attn_dp_size`. After validation the relay advertises the effective width to the router in `dp_size`. Before forwarding each request, the relay checks the current `served_model_name` from the local engine’s `/model_info`, falling back to `model_path`. Missing metadata or a mismatched model blocks the request. Use distinct served names for different checkpoints. The router keeps health checks enabled and disables the circuit breaker that counts client 4xx responses as worker failures.

Set `GENRM_ROUTER_API_KEY` to the same private value on the gateway and relays. Set a separate `GENRM_CLIENT_API_KEY` on the gateway for clients. If omitted, the gateway uses the router key. A relay can use `GENRM_ENGINE_API_KEY` to authenticate to its own engine. Keep engine and router ports private and use a trusted network for the relays.

Run a relay next to each engine. This example assumes a local engine on port 31018 with 16 attention DP ranks. Set `WORKER_IP` to the address reachable from the gateway.

```bash
python -m relax.backends.sglang.genrm_router relay \
  --host "$WORKER_IP" --engine-url http://127.0.0.1:31018 --dp-size 16
```

On the gateway host, set `MODEL` to the engine's served name and supply the relay URLs. The gateway starts and stops the native router on loopback.

```bash
python -m relax.backends.sglang.genrm_router serve \
  --model "$MODEL" --dp-size 16 \
  --worker-urls "http://$WORKER_IP_1:31020" "http://$WORKER_IP_2:31020"
```

Wait for `GET http://127.0.0.1:31100/health` to return 200. This checks every expected model and rank in the registry. Send requests to `http://127.0.0.1:31100/v1/chat/completions` with the client key as a bearer token. Set `--host` to make the gateway reachable from other machines.

The native router assigns each new key to a least-loaded replica. Clients can supply `X-SMG-Routing-Key` for affinity. Otherwise each request gets a fresh key by default. For shared text rubrics, `--prefix-chars 4096 --prefix-limit 32768` groups requests with the same first 4096 characters of string message content only when `max_completion_tokens` equals 32768. The router never reuses a score.

## HTTP Endpoints

<SwaggerUI specUrl="/openapi/genrm.json" />

## Source

- Implementation: [`relax/components/genrm.py`](https://github.com/redai-studio/Relax/blob/main/relax/components/genrm.py)
- Base class: [`relax/components/base.py`](https://github.com/redai-studio/Relax/blob/main/relax/components/base.py)
