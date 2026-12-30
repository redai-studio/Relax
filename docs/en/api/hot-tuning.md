# Hot-Tuning API

[Download OpenAPI JSON](/openapi/hot_tune.json) · [Enable hot-tuning](../guide/hot-tuning.md) · [Candidates and receipts](../../../examples/hot_tune/http-api.md)

Expand an operation and select a request under **Examples**. This page is for reference. Send requests to the job’s Ray Serve address with `Authorization: Bearer <token>`. Keep tokens out of public pages.

| Group | Endpoint | Token directory |
| --- | --- | --- |
| Job | `/hot-tune/roles` lists the mode and roles. Inspect capabilities, submit changes and collect diagnostics by role. | `hot_tune.directory` |
| Rollout | `/rollout/updates` reads and updates the inference pool directly. | `hot_tune.directory/rollout` |
| SFT | `/actor/sft` lists call sites, updates training, collects diagnostics and controls training pauses. | `sft_updates.directory` |

Read the `token` field in each directory’s `http-token.json`. Both endpoints for a role share revisions and receipts. HTTP 202 means the request was accepted. If the response includes an `id`, use it to poll for the outcome. An SFT pause request returns no ID. Poll `GET /actor/sft/training` until `status` is `paused`.

## Verify a Rollout canary

Use either `/hot-tune/roles/rollout/updates` or `/rollout/updates` as the root. Each DP index identifies one independent engine including its complete TP group.

1. **Inspect the pool.** GET the root and check `targets`, `layout` and `active_revision`. Number replicas from zero in layout order. The example needs at least two replicas and a request limit within the reserved capacity.
2. **Stage the change.** POST `/plan` using **Rollout canary** with the selected `dp_ranks`. Once GET `/{id}` reports `planned`, POST **Apply plan** to the root. Wait for `applied` and check the snapshot’s `canary` and the receipt’s `receipts[].dp_rank`.
3. **Promote.** After evaluating the canary, POST **Promote Rollout canary** to the root with the canary apply ID and latest revision. Verify that only the remaining replicas changed.
4. **Roll back.** POST `/{identifier}/rollback` with the canary apply ID during staging or the promotion ID to restore the entire pool after promotion. Check the new receipt for `rolled_back`.

## HTTP endpoints

<SwaggerUI specUrl="/openapi/hot_tune.json" />
