# Mooncake HiCache

Use the Mooncake TCP store with SGLang rollout by adding these flags to a Relax training recipe.

```bash
--sglang-enable-hierarchical-cache \
--sglang-enable-cache-report \
--sglang-hicache-size 8 \
--sglang-hicache-mem-layout page_first_direct \
--sglang-hicache-io-backend direct \
--sglang-hicache-write-policy write_through \
--sglang-hicache-storage-backend mooncake \
--sglang-hicache-storage-backend-extra-config '{"master_server_address":"store.example:50051","metadata_server":"P2PHANDSHAKE","protocol":"tcp","global_segment_size":"4gb","prefetch_threshold":128}'
```

Run `mooncake_master --rpc_port=50051` on a host reachable by the rollout engines. Set `MOONCAKE_LOCAL_HOSTNAME` per node if Mooncake traffic uses a dedicated network interface. The Relax CUDA 12 and CUDA 13 Dockerfiles install Mooncake 0.3.14 and verify that the Store API and master executable are present.

Relax assigns the rollout pool a cache namespace. Patched SGLang includes that namespace and the serving weight version in cache keys. Same-version replicas can share compatible prefixes. A weight publication can reuse the existing pause and cache flush sequence.

- `rollout/prefix_cache_storage_cached_tokens` counts prompt tokens read from storage.
- `rollout/prefix_cache_storage_hit_rate` divides restored tokens by reported prompt tokens.
- SGLang exposes prefetch matches, effective storage hits and prefetch failures by reason.
- Mooncake Master exposes capacity, live clients, keys and eviction counters at its admin metrics endpoint.
