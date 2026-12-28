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

For a dedicated judge, the GenRM Serve deployment selects an instance by the request body's `route_key`. Each `GenRMManager` owns its engines, memory offload and onload, recovery, shutdown and one SGLang Router. Use the Relax image with the existing `--genrm-model-path` or `--genrm-instances` configuration. The manager starts routing automatically. You can skip the standalone `relay` and `serve` commands below.

- `POST /generate` retains its request and response formats. Serve templates and tokenizes text. The engine handles image inputs.
- `POST /v1/chat/completions` accepts non-streaming OpenAI chat requests. Omit `model` or use the selected instance's served name. Use `X-SMG-Routing-Key` for replica affinity.
- Each engine runs one relay on its HTTP head. The native router assigns new keys to a least-loaded engine and attention DP rank. The relay translates the rank into a header for chat. After recovery the manager registers the current heads at the same router address.
- Partial GenRM generates through the same router. Each head receives aborts for the pending request IDs only, so other requests in the pool can continue. The `--genrm-backend rollout` option keeps using the policy service.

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

## Standalone OpenAI routing

For a pool of independently served SGLang judges, `relax.backends.sglang.genrm_router` exposes non-streaming `POST /v1/chat/completions`. This deployment runs separately from Ray Serve. Use the native SGLang Router shipped in the Relax image. All engines in a pool must serve the same model alias and have the same number of routable data-parallel ranks.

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
