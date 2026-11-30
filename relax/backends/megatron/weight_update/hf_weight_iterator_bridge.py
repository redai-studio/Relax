# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import dataclasses
import re
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping
from functools import cached_property

import torch
import torch.distributed as dist
from megatron.core import mpu
from megatron.core.utils import unwrap_model


try:
    # Megatron-Bridge >= 0.6.0 moved LoRAMerge out of peft.lora into its own module.
    from megatron.bridge.peft.lora_merge import LoRAMerge
except ImportError:  # bridge <= 0.5.x
    from megatron.bridge.peft.lora import LoRAMerge


from relax.distributed.weight_sync.native_groups import fused_pair_key as _fused_pair_key
from relax.distributed.weight_sync.native_groups import native_weight_chunks
from relax.utils import device as device_utils
from relax.utils.device import device_module
from relax.utils.distributed_utils import get_gloo_group
from relax.utils.logging_utils import get_logger
from relax.utils.megatron_peft_utils import (
    is_lora_adapter_mode,
    is_lora_adapter_param,
    is_lora_enabled,
    is_lora_merge_mode,
)
from relax.utils.misc import get_hf_config
from relax.utils.types import ParamInfo

from .bridge_converter import BridgeConverter, _normalize_global_name
from .common import all_gather_param, all_gather_params_async, gdn_component_sizes, named_params_and_buffers
from .expert_gather import Bf16ExpertGather, PackedExpertGather, bucket_expert_projections, bucket_experts_by_owner
from .expert_layout import DirectExpertLayout
from .expert_routing import ExpertLayout, ExpertRouter
from .hf_weight_iterator_base import HfWeightIteratorBase
from .shard_snapshot import CudaShardInputs
from .streamed_row_projection import PLE_TABLE_SUFFIX, is_host_ple_table


logger = get_logger(__name__)

_NON_BLOCKING = device_utils.use_non_blocking_copy()


class HfWeightIteratorBridge(HfWeightIteratorBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        local_fusion_groups = [
            group
            for chunk in unwrap_model(list(self.model))
            for group in getattr(chunk, "hf_weight_fusion_groups", ())
        ]
        self._hf_weight_fusion_groups = _synchronize_fusion_groups(local_fusion_groups)
        self._bridge_converter = BridgeConverter(
            args=self.args, model=self.model, quantization_config=self.quantization_config
        )
        # All ranks must initialize Bridge tasks before buffer filtering because
        # task construction contains PP collectives.
        self._bridge_converter.init_tasks()
        self.lora_merge_mode = is_lora_enabled(self.args) and is_lora_merge_mode(self.args)
        self.lora_adapter_mode = is_lora_enabled(self.args) and is_lora_adapter_mode(self.args)
        collect_adapters = self.lora_merge_mode or self.lora_adapter_mode
        buckets_result = _build_param_info_buckets(
            self.args,
            self.model,
            buffer_is_mapped=self._bridge_converter.can_convert,
            collect_adapters=collect_adapters,
        )
        self._expert_buckets, self._non_expert_buckets, self._vanilla_key_map, self._adapter_map = buckets_result
        self._expert_broadcast_caches = [({}, {}) for _ in self._expert_buckets]
        self._expert_router: ExpertRouter | None = None
        self._async_weight_gather = (
            torch.cuda.is_available()
            and not self.quantization_config
            and not self.lora_merge_mode
            and not self.lora_adapter_mode
        )
        self._gdn_split_sizes = {}
        if self._async_weight_gather:
            names = {
                info.name.replace(".to_wrap.", ".")
                for bucket in self._non_expert_buckets
                for info in bucket
                if info.attrs.get("tensor_model_parallel")
                and info.attrs.get("parallel_mode") != "duplicated"
                and ("self_attention.conv1d.weight" in info.name or "self_attention.in_proj.weight" in info.name)
            }
            if names:
                config = get_hf_config(self.args.hf_checkpoint)
                tp_size = mpu.get_tensor_model_parallel_world_size()
                self._gdn_split_sizes = {name: gdn_component_sizes(config, tp_size, name) for name in names}
        self._bf16_expert_buckets = None
        self._bf16_expert_gathers = []
        self._packed_expert_sync = False
        self._direct_expert_layout = None
        # Complete BF16 experts are owned locally at ETP1/PP1. FSDP experts
        # must first gather their EDP shards through the ordinary export path.
        # Other layouts retain Bridge's PP/TP/quantization/LoRA path.
        if (
            not getattr(self.args, "use_megatron_fsdp", False)
            and torch.cuda.is_available()
            and not self.quantization_config
            and not self.lora_merge_mode
            and not self.lora_adapter_mode
            and mpu.get_pipeline_model_parallel_world_size() == 1
            and mpu.get_virtual_pipeline_model_parallel_world_size() in (None, 1)
            and mpu.get_expert_tensor_parallel_world_size() == 1
            and mpu.get_expert_model_parallel_world_size() > 1
            and self._expert_buckets
            and all(info.dtype == torch.bfloat16 for bucket in self._expert_buckets for info in bucket)
        ):
            infos = [info for bucket in self._expert_buckets for info in bucket]
            ranks = dist.get_process_group_ranks(mpu.get_expert_model_parallel_group())
            budget = self.args.update_weight_buffer_size
            if all(info.src_rank in ranks and 0 < info.size <= budget for info in infos):
                self._bf16_expert_buckets = bucket_experts_by_owner(infos, self.args.update_weight_buffer_size, ranks)
                self._bf16_expert_gathers = [Bf16ExpertGather() for _ in self._bf16_expert_buckets]
        if self.lora_merge_mode:
            self.lora_alpha = self.args.lora_alpha
            self.lora_dim = self.args.lora_rank
            # Expert LoRA merge selects a per-expert adapter slice locally on the owning EP
            # rank (no ETP collective). Expert-TP > 1 would need an ETP all-gather that only
            # the single owning rank reaches -> deadlock; fail loud rather than mis-merge.
            # MoE LoRA merge is therefore supported only with expert-tensor-parallel-size=1
            # (expert-model-parallel-size / EP may be > 1). Attention/dense LoRA is unaffected.
            assert mpu.get_expert_tensor_parallel_world_size() == 1, (
                "MoE LoRA merge mode requires --expert-tensor-parallel-size 1 "
                f"(got {mpu.get_expert_tensor_parallel_world_size()}). Set ETP=1 (EP may stay > 1), "
                "or use --lora-adapter-mode: in colocate the reference stays in-process (no fold), "
                "so colocate adapter mode is unaffected by ETP. (Fully-async off-policy adapter mode "
                "DOES fold expert deltas for actor_fwd and so also needs ETP=1.)"
            )

    def configure_direct_experts(self, layout: DirectExpertLayout | None) -> bool:
        """Select packed export only after the colocated receiver layout is
        known."""
        if self._packed_expert_sync and layout == self._direct_expert_layout:
            return True
        if not self._packed_expert_sync and layout is None:
            return False
        self._packed_expert_sync = False
        self._direct_expert_layout = None
        if self._bf16_expert_buckets is None:
            return False
        infos = [info for bucket in self._bf16_expert_buckets for info in bucket]
        ranks = dist.get_process_group_ranks(mpu.get_expert_model_parallel_group())
        # Reconnect may disable a previous direct plan. Restore standard HF export.
        self._bf16_expert_buckets = bucket_experts_by_owner(infos, self.args.update_weight_buffer_size, ranks)
        self._bf16_expert_gathers = [Bf16ExpertGather() for _ in self._bf16_expert_buckets]
        if layout is None or layout.num_experts != self.args.num_experts:
            return False
        if not self._bridge_converter.supports_packed_experts([info.name for info in infos]):
            return False
        try:
            buckets = bucket_expert_projections(infos, layout.num_experts, ranks)
        except ValueError:
            return False
        packed_buckets, gathers = [], []
        for bucket in buckets:
            expected = (
                (2 * layout.intermediate_size, layout.hidden_size)
                if ".linear_fc1." in bucket[0].name
                else (layout.hidden_size, layout.intermediate_size)
            )
            if tuple(bucket[0].shape) != expected:
                return False
            # Preserve the whole-projection fast path for small layers. Larger
            # projections use bounded native slices, negotiated with SGLang.
            if sum(info.size for info in bucket) <= 2 * self.args.update_weight_buffer_size:
                packed_buckets.append(bucket)
                gathers.append(PackedExpertGather(layout.num_experts))
            else:
                if not layout.supports_expert_slices:
                    return False
                # Keep owners loading/packing in parallel. A global contiguous
                # slice would serialize CPU-to-GPU staging on just one owner.
                local_count = layout.num_experts // len(ranks)
                per_owner = max(1, self.args.update_weight_buffer_size // (len(ranks) * bucket[0].size))
                active_owners = min(len(ranks), self.args.update_weight_buffer_size // (per_owner * bucket[0].size))
                if not active_owners:
                    return False
                for offset in range(0, local_count, per_owner):
                    for first_owner in range(0, len(ranks), active_owners):
                        ranges = [
                            (
                                owner * local_count + offset,
                                owner * local_count + min(offset + per_owner, local_count),
                            )
                            if first_owner <= owner < first_owner + active_owners
                            else (owner * local_count, owner * local_count)
                            for owner in range(len(ranks))
                        ]
                        packed_buckets.append([info for start, end in ranges for info in bucket[start:end]])
                        gathers.append(PackedExpertGather(layout.num_experts, expert_ranges=ranges))
        self._bf16_expert_buckets = packed_buckets
        self._bf16_expert_gathers = gathers
        self._packed_expert_sync = True
        self._direct_expert_layout = layout
        return True

    def configure_expert_routing(
        self,
        layout: ExpertLayout | None,
        *,
        payload_group: dist.ProcessGroup | None = None,
        metadata_group: dist.ProcessGroup | None = None,
        allow_replicas: bool = False,
    ) -> None:
        source_buckets = getattr(self, "_source_expert_buckets", self._expert_buckets)
        if layout is None:
            if self._expert_router is not None:
                self._expert_buckets = source_buckets
                self._expert_router = None
                self._bf16_expert_buckets, self._bf16_expert_gathers = self._routed_previous_gather
                self._unrouted_expert_buckets = []
                self._unrouted_expert_broadcast_caches = []
            return
        if (
            mpu.get_expert_tensor_parallel_world_size() != 1
            or not allow_replicas
            and mpu.get_expert_model_parallel_world_size() * mpu.get_pipeline_model_parallel_world_size()
            != layout.world_size
        ):
            raise ValueError("Expert routing requires ETP=1 and unique owners across PP*EP=world")
        # Derive owners from actual local backup keys, not a PP/EP relay rank.
        # Exchange once so every rank has exactly the same source buckets.
        rank = dist.get_rank(metadata_group)
        owned, error = [], None
        try:
            for bucket in source_buckets:
                for info in bucket:
                    if info.name in self._vanilla_key_map and (
                        not allow_replicas or self._bridge_converter.supports_routed_expert(info.name)
                    ):
                        if allow_replicas and info.dtype != torch.bfloat16:
                            raise ValueError("Automatic expert routing requires complete BF16 source experts")
                        owned.append(dataclasses.replace(info, src_rank=rank))
        except Exception as exc:
            error = str(exc)
        all_owned = [None] * layout.world_size
        dist.all_gather_object(all_owned, (owned, error), group=metadata_group)
        if any(error is not None for _, error in all_owned):
            raise ValueError(f"Expert routing source capability check failed: {[error for _, error in all_owned]}")
        elected = {}
        for entries, _ in all_owned:
            for info in entries:
                previous = elected.get(info.name)
                if previous is not None:
                    if not allow_replicas:
                        raise ValueError("Expert routing requires nonempty, globally unique expert owners")
                    if (previous.dtype, previous.shape, previous.size, previous.attrs) != (
                        info.dtype,
                        info.shape,
                        info.size,
                        info.attrs,
                    ):
                        raise ValueError(f"Expert replicas disagree on their schema: {info.name}")
                if previous is None or info.src_rank < previous.src_rank:
                    elected[info.name] = info
        infos = sorted(elected.values(), key=lambda info: info.name)
        if not infos:
            raise ValueError("Expert routing requires nonempty, globally unique expert owners")
        buckets = _bucket_experts_by_owner(
            infos, self.args.update_weight_buffer_size, layout, receive_budget=self._routed_ipc_budget
        )
        router = ExpertRouter(layout, payload_group=payload_group, metadata_group=metadata_group)
        if getattr(self, "_packed_expert_sync", False):
            self.configure_direct_experts(None)
        if self._expert_router is None:
            self._routed_previous_gather = (self._bf16_expert_buckets, self._bf16_expert_gathers)
        self._source_expert_buckets = source_buckets
        # Stacked tower experts and MTP keep their original Bridge export.
        unrouted = [info for bucket in source_buckets for info in bucket if info.name not in elected]
        self._unrouted_expert_buckets = _bucket_by_size(unrouted, self.args)
        self._unrouted_expert_broadcast_caches = [({}, {}) for _ in self._unrouted_expert_buckets]
        self._expert_buckets = buckets
        self._expert_router = router
        self._bf16_expert_buckets = None
        if rank == 0:
            logger.info("[Bridge Expert Routing] configured %d parallel source rounds", len(self._expert_buckets))

    @property
    def _routed_ipc_budget(self) -> int:
        budget = self.args.update_weight_buffer_size
        # BF16 uses no quantization scratch and each IPC is acknowledged before
        # advancing. Preserve the conservative existing MXFP4 staging budget.
        return max(1, budget // 3) if self.quantization_config else budget

    def weight_sync_process_groups(self) -> list[dist.ProcessGroup]:
        """All collectives used by this iterator, including ordinary TP/ETP."""
        dimensions = (
            (mpu.get_pipeline_model_parallel_world_size, mpu.get_pipeline_model_parallel_group),
            (mpu.get_expert_model_parallel_world_size, mpu.get_expert_model_parallel_group),
            (mpu.get_tensor_model_parallel_world_size, mpu.get_tensor_model_parallel_group),
            (mpu.get_expert_tensor_parallel_world_size, mpu.get_expert_tensor_parallel_group),
        )
        return [group() for size, group in dimensions if size() > 1]

    def _iter_routed_expert_chunks(
        self, megatron_local_weights: Mapping[str, torch.Tensor]
    ) -> Iterator[list[tuple[str, torch.Tensor]]]:
        router = self._expert_router
        router.reset_metrics()
        self._bridge_converter.init_tasks()
        self._bridge_converter.broadcast_and_apply_configs()
        device = device_utils.make_current_torch_device()
        convert_seconds = route_seconds = 0.0
        pending = []
        pending_bytes = [0] * router.layout.world_size
        rounds = 0
        ipc_chunks = 0
        ipc_budget = self._routed_ipc_budget
        for bucket_index, bucket_infos in enumerate(self._expert_buckets):
            start = time.monotonic()
            converted = []
            error = None
            # ETP=1: only owners load weights; copies and quantization run in
            # stream order, without non-owner allocations or a device sync.
            try:
                for info in bucket_infos:
                    if info.src_rank == router.rank:
                        tensor = megatron_local_weights[self._vanilla_key_map[info.name]].to(
                            device=device, non_blocking=_NON_BLOCKING
                        )
                        converted.extend(self._bridge_converter.convert(info.name, tensor))
                        del tensor
                raw_bytes = sum(info.size for info in bucket_infos if info.src_rank == router.rank)
                if sum(t.numel() * t.element_size() for _, t in converted) > raw_bytes:
                    raise ValueError("Routed MXFP4 tensors exceed their source-byte budget")
            except Exception as exc:
                error = str(exc)
            convert_seconds += time.monotonic() - start
            start = time.monotonic()
            result = router.exchange(bucket_index, converted, device, error=error, receive_budget=ipc_budget)
            route_seconds += time.monotonic() - start
            # Every rank has the same destination vector from the schema plan.
            # Accumulate per destination before taking the maximum: summing
            # individual bucket maxima overcounts buckets sent to different EP
            # shards and creates many mostly empty IPC requests.
            combined_bytes = [a + b for a, b in zip(pending_bytes, router.destination_bytes, strict=True)]
            if rounds and max(combined_bytes) > ipc_budget:
                yield pending
                pending = []
                combined_bytes = list(router.destination_bytes)
                rounds = 0
                ipc_chunks += 1
            pending.extend(result)
            pending_bytes = combined_bytes
            rounds += 1
            del converted, result
        if rounds:
            yield pending
            ipc_chunks += 1
        if router.rank == 0:
            logger.info(
                "[Bridge Expert Routing] buckets=%d ipc_chunks=%d convert=%.2fs route=%.2fs "
                "payload_bytes=%d full_replica_bytes=%d",
                len(self._expert_buckets),
                ipc_chunks,
                convert_seconds,
                route_seconds,
                router.payload_bytes,
                router.replicated_bytes,
            )

    def get_hf_weight_chunks(self, megatron_local_weights):
        if self._bf16_expert_buckets is not None:
            expert_chunks = self._iter_bf16_expert_chunks(megatron_local_weights)
            if self._packed_expert_sync:
                yield from _chunk_with_mla_pairing(
                    params,
                    chunk_size,
                    extra_fused_groups=fusion_groups,
                )
                # Yield each native projection/range immediately
                # instead of materializing the next layer through chunk lookahead.
                yield from expert_chunks
                return
            params = chain(params, chain.from_iterable(expert_chunks))
        elif self._expert_router is not None:
            yield from self._iter_routed_expert_chunks(megatron_local_weights)
        yield from _chunk_with_mla_pairing(
            params,
            chunk_size,
            extra_fused_groups=fusion_groups,
            yield_large_singletons=native_expert_export and backup_done is not None and bool(self.quantization_config),
        )

    def _iter_bf16_expert_params(self, megatron_local_weights, *, include_non_experts=True):
        # Preserve the current GDN and vision conversion; only expert ownership
        # and transport differ. ETP1 owners already hold complete expert tensors.
        if include_non_experts:
            yield from self._iter_hf_params(megatron_local_weights, include_experts=False)
        for chunk in self._iter_bf16_expert_chunks(megatron_local_weights):
            yield from chunk

    def _iter_bf16_expert_chunks(self, megatron_local_weights):
        group = mpu.get_expert_model_parallel_group()
        rank = dist.get_rank(group=dist.group.WORLD)
        device = device_utils.make_current_torch_device()
        for infos, gather in zip(self._bf16_expert_buckets, self._bf16_expert_gathers, strict=True):
            converted = []
            for info in infos:
                if info.src_rank == rank:
                    tensor = (
                        megatron_local_weights[self._vanilla_key_map[info.name]]
                        .detach()
                        .to(device=device, non_blocking=_NON_BLOCKING)
                    )
                    converted.extend(self._bridge_converter.convert(info.name, tensor))
                    del tensor
            gathered = gather(converted, group=group, device=device)
            del converted
            yield gathered
            del gathered

    @cached_property
    def host_ple_sources(self) -> dict[str, str]:
        return {
            info.name: _normalize_global_name(info.name)
            for bucket in self._non_expert_buckets
            for info in bucket
            if is_host_ple_table(info.name)
        }

    def _load_non_expert_bucket(self, infos, weights, device, rank, merge_fn):
        if not self.host_ple_sources or not any(info.name in self.host_ple_sources for info in infos):
            return _load_and_broadcast(infos, weights, self._vanilla_key_map, device, rank, merge_fn=merge_fn)

        # Only the PP owner supplies a TP-local host shard. Bridge exchanges
        # the owner geometry and broadcasts one bounded row window at a time.
        ordinary = [info for info in infos if info.name not in self.host_ple_sources]
        loaded = iter(
            _load_and_broadcast(ordinary, weights, self._vanilla_key_map, device, rank, merge_fn=merge_fn)
            if ordinary
            else ()
        )
        raw = weights.shards if isinstance(weights, CudaShardInputs) else weights
        params = []
        for info in infos:
            if info.name in self.host_ple_sources:
                params.append(raw[self._vanilla_key_map[info.name]] if info.src_rank == rank else None)
            else:
                params.append(next(loaded))
        return params

    def frozen_ple_inputs(self, weights: Mapping[str, torch.Tensor]) -> dict[str, tuple] | None:
        """Identify the immutable lookup buffer actually selected for this
        publication."""
        from megatron.bridge.models.qwen.qwen4_exp_bridge import PLENGramEmbeddingMapping
        from megatron.core.transformer.per_layer_embedding import PinnedVocabParallelEmbedding

        stamps = {}
        for name, global_name in self.host_ple_sources.items():
            key = self._vanilla_key_map.get(name)
            if key is None:
                continue  # PP non-owner
            _, task = self._bridge_converter._lookup_task(global_name)
            if task is None or type(task.mapping) is not PLENGramEmbeddingMapping:
                return None
            module = task.megatron_module
            if type(module) is not PinnedVocabParallelEmbedding or not module._table_loaded:
                return None
            weight = module.get_buffer("weight")
            source = weights[key]
            if (
                weight.requires_grad
                or weight.device.type != "cpu"
                or source.dtype != weight.dtype
                or not source.is_set_to(weight)
            ):
                return None  # A separately captured Actor backup has its own lifetime.
            stamps[key] = (
                id(weight),
                weight.data_ptr(),
                weight._version,
                tuple(weight.shape),
                weight.dtype,
                tuple(task.mapping.hf_param.items()),
                self.args.hf_checkpoint,
                getattr(self.args, "load", None),
            )
        return stamps

    def iter_native_rows(self, weights, *, selected=None, observe=None, converter=None):
        """Run the original quantized Bridge conversions for the chosen global
        parameters."""
        stream = self._iter_hf_params(weights, selected=selected, observe=observe, converter=converter)
        return native_weight_chunks(stream, self.args.update_weight_buffer_size)

    def _unique_expert_owner_mesh(self, metadata_group):
        """Return the original EP group only when each expert has one source
        owner."""
        if (
            not self._expert_buckets
            or self.lora_merge_mode
            or self.lora_adapter_mode
            or mpu.get_pipeline_model_parallel_world_size() != 1
            or mpu.get_expert_tensor_parallel_world_size() != 1
            or mpu.get_expert_model_parallel_world_size() <= 1
        ):
            return None
        ep = mpu.get_expert_model_parallel_group()
        etp = mpu.get_expert_tensor_parallel_group()
        if (
            etp is None
            or dist.get_process_group_ranks(etp) != [dist.get_rank(group=dist.group.WORLD)]
            or set(dist.get_process_group_ranks(ep)) != set(dist.get_process_group_ranks(metadata_group))
        ):
            return None
        return ep

    def _convert_owned_experts(self, infos, weights, device):
        """Use the seed's native converter with the same singleton expert TP
        gather."""
        converter = self._bridge_converter.for_snapshot()
        rank = dist.get_rank(group=dist.group.WORLD)
        owned = [info for info in infos if info.src_rank == rank]
        params = _load_to_gpu(owned, weights, self._vanilla_key_map, device, rank) if owned else []
        return {
            info.name: converter.convert(info.name, all_gather_param(self.args, info.name, param))
            for info, param in zip(owned, params, strict=True)
        }

    def _iter_hf_params(
        self, megatron_local_weights, *, include_experts=True, selected=None, observe=None, converter=None
    ):
        """Yield individual (name, tensor) pairs for all params.

        Expert weights: load → TP gather + convert (src_rank only) →
        PP+EP broadcast via _broadcast_converted_bucket.

        Non-expert weights: FSDP ungather (src_rank only) → PP/EP broadcast
        (BF16) → TP all-gather → bridge convert.
        """
        param_count = 0
        t_bcast_total = 0.0
        t_gather_total = 0.0
        t_convert_total = 0.0
        t_start = time.monotonic()
        device = device_utils.make_current_torch_device()
        rank = dist.get_rank()
        # Eagerly init bridge converter so all ranks are ready before broadcast.
        converter = converter or self._bridge_converter
        converter.init_tasks()
        converter.broadcast_and_apply_configs()

        # In LoRA merge mode, fold each adapter into its base weight at load time
        # (on the owning rank), so the rest of the pipeline sees a single merged model.
        merge_fn = self._merge_base_with_adapter if self.lora_merge_mode else None

        def load_bucket(infos: Sequence[ParamInfo]) -> list[torch.nn.Parameter]:
            params = _load_to_gpu(
                infos, megatron_local_weights, self._vanilla_key_map, device, rank, merge_fn=merge_fn
            )
            if backup_done is None:
                device_module.synchronize()
            else:
                # The CPU backup runs on a separate stream and may still be in flight.
                device_module.current_stream().synchronize()
            return params

        # --- Expert weights: quantize-before-broadcast path ---
        expert_buckets = (
            self._expert_buckets if native_expert_export else getattr(self, "_unrouted_expert_buckets", [])
        )
        caches = (
            self._expert_broadcast_caches
            if native_expert_export
            else getattr(self, "_unrouted_expert_broadcast_caches", [])
        )
        for bucket_infos, phase_caches in zip(expert_buckets, caches, strict=True):
            if selected is not None:
                bucket_infos = [info for info in bucket_infos if info.name in selected]
                if not bucket_infos:
                    continue
                # Keep the cached full-bucket metadata for its original owners/order.
                phase_caches = None
            t_c0 = time.monotonic()
            params = load_bucket(bucket_infos)
            all_converted = []
            for info, param in zip(bucket_infos, params, strict=True):
                gathered = all_gather_param(self.args, info.name, param)
                if rank == info.src_rank:
                    all_converted.append(converter.convert(info.name, gathered))
                else:
                    all_converted.append(None)
                del gathered
            del params
            t_convert_total += time.monotonic() - t_c0

            t_b0 = time.monotonic()
            results = _broadcast_converted_bucket(
                bucket_infos, all_converted, device, phase_caches=phase_caches, observe=observe
            )
            t_bcast_total += time.monotonic() - t_b0
            param_count += len(results)
            yield from results
            del all_converted, results

        # --- Non-expert weights: original path ---
        for bucket_infos in self._non_expert_buckets:
            if selected is not None:
                bucket_infos = [info for info in bucket_infos if info.name in selected]
                if not bucket_infos:
                    continue
            t_b0 = time.monotonic()
            params = self._load_non_expert_bucket(bucket_infos, megatron_local_weights, device, rank, merge_fn)
            t_b1 = time.monotonic()
            t_bcast_total += t_b1 - t_b0

            gathered_params = None
            if self._async_weight_gather:
                t_g0 = time.monotonic()
                gathered_params = iter(
                    all_gather_params_async(
                        [
                            (info, param)
                            for info, param in zip(bucket_infos, params, strict=True)
                            if not info.name.endswith(PLE_TABLE_SUFFIX)
                        ],
                        gdn_split_sizes=self._gdn_split_sizes,
                    )
                )
                t_gather_total += time.monotonic() - t_g0
            for info, param in zip(bucket_infos, params, strict=True):
                if info.name.endswith(PLE_TABLE_SUFFIX):
                    # Bridge's PLE mapping assembles one HF shard per TP collective.
                    # A full TP gather here would materialize the entire n-gram
                    # table (and convert() would retain all its shard views).
                    shards = converter.iter_ple_shards(info.name, param, all_pp_stages=True)
                    while True:
                        t_g0 = time.monotonic()
                        try:
                            converted = next(shards)
                        except StopIteration:
                            break
                        t_convert_total += time.monotonic() - t_g0
                        param_count += 1
                        if observe is not None:
                            observe(info.name, (converted,))
                        yield converted
                        del converted
                    del param
                    continue

                t_g0 = time.monotonic()
                gathered = (
                    all_gather_param(self.args, info.name, param) if gathered_params is None else next(gathered_params)
                )
                t_g1 = time.monotonic()
                t_gather_total += t_g1 - t_g0

                converted = converter.convert(info.name, gathered)
                t_convert_total += time.monotonic() - t_g1

                param_count += len(converted)
                if observe is not None:
                    observe(info.name, converted)
                yield from converted
                del gathered, converted

            del params, gathered_params

        if rank == 0:
            logger.info(
                "[Bridge Fast] params=%d | bcast=%.1fs | tp_gather=%.1fs | convert=%.1fs | total=%.1fs",
                param_count,
                t_bcast_total,
                t_gather_total,
                t_convert_total,
                time.monotonic() - t_start,
            )

    def _merge_base_with_adapter(self, info, param, megatron_local_weights, device):
        """Fold this param's LoRA adapter into the base weight, in Megatron-
        sharded space.

        Returns a new Parameter ``base + (alpha/dim)·(B @ A)`` with the SAME shape,
        dtype and TP attributes as ``param`` — so the downstream gather/convert path
        treats it identically to a non-LoRA base weight. Returns ``param`` unchanged
        for weights that have no paired adapter (layernorms, router, embeddings, ...).

        Only called on the rank that owns ``param`` (``rank == info.src_rank``). The
        merge math (incl. the TP all-gather of the sharded adapter dim) is delegated to
        ``megatron.bridge.peft.lora.LoRAMerge`` — the same implementation the upstream
        bridge export uses — to avoid drifting from its conventions.
        """
        slot = self._adapter_map.get(_base_param_prefix(info.name))
        if slot is None or "in" not in slot or "out" not in slot:
            return param

        linear_in = megatron_local_weights[slot["in"]]
        linear_out = megatron_local_weights[slot["out"]]

        if ".experts." in info.name:
            # Grouped experts: base is per-expert (``...weight{N}``) while the adapter is a
            # single grouped tensor on this EP rank. Select expert N's local slice.
            if linear_in.ndim > 2:
                ep_size = mpu.get_expert_model_parallel_world_size()
                ep_rank = mpu.get_expert_model_parallel_rank()
                global_idx = int(re.search(r"weight(\d+)$", info.name).group(1))
                local_idx = global_idx - ep_rank * self.args.num_experts // ep_size
                # Slice on CPU before moving to device: only this expert's slice is used.
                linear_in = linear_in[local_idx]
                linear_out = linear_out[local_idx]
            tp_group = mpu.get_expert_tensor_parallel_group()
        else:
            tp_group = mpu.get_tensor_model_parallel_group()

        linear_in = linear_in.to(device=device).float()
        linear_out = linear_out.to(device=device).float()

        merged = (
            LoRAMerge()
            .merge(
                param.data.float(),
                linear_out,
                linear_in,
                self.lora_alpha,
                self.lora_dim,
                tp_group=tp_group,
            )
            .to(param.dtype)
        )

        merged_param = torch.nn.Parameter(merged, requires_grad=False)
        for key, value in info.attrs.items():
            setattr(merged_param, key, value)
        return merged_param


def _base_param_prefix(name):
    """Strip the LoRA base suffix ``.to_wrap.weight`` (and any expert
    ``weight{N}``) so it matches the key produced by
    ``_adapter_base_prefix``."""
    return re.sub(r"\.to_wrap\.weight\d*$", "", name)


def _adapter_base_prefix(name):
    """Strip the LoRA adapter suffix so it matches ``_base_param_prefix``."""
    return name.replace(".adapter.linear_in.weight", "").replace(".adapter.linear_out.weight", "")


def _build_param_info_buckets(args, model, buffer_is_mapped: Callable[[str], bool], collect_adapters=False):
    """Build ParamInfo buckets and vanilla-key mapping at init time.

    Exchanges parameter metadata across PP/EP ranks so every rank knows about
    all params.  Also records the vanilla-key (TensorBackuper dict key) for
    each param owned by the current rank.

    When ``collect_adapters`` is set (LoRA merge mode), LoRA adapter params are
    pulled OUT of the conversion buckets (they have no standalone bridge mapping)
    and returned in ``adapter_map`` keyed by base prefix, so the iterator can
    splice them into their base weight at load time.

    Returns:
        expert_buckets: list of ParamInfo lists for expert params
        non_expert_buckets: list of ParamInfo lists for non-expert params
        vanilla_key_map: dict mapping global_name -> vanilla_key (only for
            params owned by this PP rank)
        adapter_map: dict base_prefix -> {"in": vanilla_key, "out": vanilla_key}
            for LoRA adapters owned by this rank (empty unless collect_adapters)

    Under Megatron-FSDP a TP-sharded param's raw ``.shape`` is the fully
    TP-*and*-FSDP-unsharded logical shape: ``make_fsdp_dtensor`` re-wraps the
    already-TP-sharded local tensor as a DTensor whose declared global shape has
    the TP dim multiplied back in (``global_shape[tp_dim] *= tp_mesh.mesh.numel()``),
    on top of the FSDP dim it actually shards. ``ParamInfo.shape`` must instead be
    the Megatron-native, still-TP-sharded per-rank shape — the wire format
    ``_pp_broadcast``/``_ep_broadcast`` place on the wire and non-owning ranks
    allocate receive buffers for. Derive this from the mesh placements without
    gathering any weights during bucket construction.
    """
    rank = dist.get_rank()
    pp_size = mpu.get_pipeline_model_parallel_world_size()
    ep_size = mpu.get_expert_model_parallel_world_size()

    vanilla_iter = named_params_and_buffers(args, model, convert_to_global_name=False, include_persistent_buffers=True)
    global_iter = named_params_and_buffers(args, model, convert_to_global_name=True, include_persistent_buffers=True)

    local_infos = {}
    vanilla_key_map = {}
    adapter_map: dict[str, dict[str, str]] = {}
    for (v_name, v_param), (g_name, _g_param) in zip(vanilla_iter, global_iter, strict=True):
        if not isinstance(v_param, torch.nn.Parameter) and not buffer_is_mapped(g_name):
            continue
        if collect_adapters and is_lora_adapter_param(g_name):
            # LoRA adapter param: keep it out of the conversion buckets (no standalone
            # bridge mapping) and record its vanilla key for load-time merging.
            slot = adapter_map.setdefault(_adapter_base_prefix(g_name), {})
            if ".linear_in." in g_name:
                slot["in"] = v_name
            elif ".linear_out." in g_name:
                slot["out"] = v_name
            continue
        wire_shape = fsdp_tp_local_shape(v_param)
        local_infos[g_name] = ParamInfo(
            name=g_name,
            dtype=v_param.dtype,
            shape=wire_shape,
            attrs={
                "tensor_model_parallel": getattr(v_param, "tensor_model_parallel", False),
                "partition_dim": getattr(v_param, "partition_dim", -1),
                "partition_stride": getattr(v_param, "partition_stride", 1),
                "parallel_mode": getattr(v_param, "parallel_mode", None),
            },
            size=wire_shape.numel() * v_param.element_size(),
            src_rank=rank,
        )
        vanilla_key_map[g_name] = v_name

    # Exchange across PP so every rank has all PP stages' param infos.
    if pp_size > 1:
        pp_infos_list: list[None | tuple[int, dict]] = [None] * pp_size
        dist.all_gather_object(
            obj=(rank, local_infos),
            object_list=pp_infos_list,
            group=mpu.get_pipeline_model_parallel_group(),
        )
        for src_rank, infos in pp_infos_list:
            if src_rank == rank:
                continue
            for name, info in infos.items():
                if name in local_infos:
                    if local_infos[name].src_rank > src_rank:
                        local_infos[name] = info
                else:
                    local_infos[name] = info

    # Exchange across EP so every rank has all expert indices.
    # Only expert params need src_rank update — non-expert params are
    # replicated across EP and already have the correct PP-local src_rank.
    if ep_size > 1:
        ep_infos_list: list[None | tuple[int, dict]] = [None] * ep_size
        dist.all_gather_object(
            obj=(rank, local_infos),
            object_list=ep_infos_list,
            group=mpu.get_expert_model_parallel_group(),
        )
        for src_rank, infos in ep_infos_list:
            for name, info in infos.items():
                if name not in local_infos:
                    local_infos[name] = dataclasses.replace(info, src_rank=src_rank)
                elif ".experts." in name and info.src_rank < local_infos[name].src_rank:
                    local_infos[name] = dataclasses.replace(local_infos[name], src_rank=info.src_rank)

    # Sort deterministically and split expert / non-expert.
    all_infos = sorted(local_infos.values(), key=lambda info: info.name)
    expert_infos = [i for i in all_infos if ".experts." in i.name]
    non_expert_infos = [i for i in all_infos if ".experts." not in i.name]

    expert_buckets = _bucket_by_size(expert_infos, args)
    non_expert_buckets = _bucket_by_size(non_expert_infos, args)

    return expert_buckets, non_expert_buckets, vanilla_key_map, adapter_map


def _bucket_experts_by_owner(
    infos: list[ParamInfo], buffer_size: int, layout: ExpertLayout, *, receive_budget: int | None = None
) -> list[list[ParamInfo]]:
    """Run owner-local buckets concurrently with conservative BF16 byte
    bounds."""
    by_owner: dict[int, list[ParamInfo]] = {}
    destination_owners: dict[int, set[int]] = {}
    for info in infos:
        match = re.search(r"\.experts\.linear_fc[12]\.weight(\d+)$", info.name)
        if match is None or not 0 <= info.src_rank < layout.world_size:
            raise ValueError(f"Unsupported routed Megatron expert: {info.name}")
        for destination in layout.expert_destinations(int(match[1])):
            destination_owners.setdefault(destination, set()).add(info.src_rank)
        by_owner.setdefault(info.src_rank, []).append(info)
    fanin = max(len(owners) for owners in destination_owners.values())
    # MXFP4 packed+scale bytes must not exceed the original BF16 bytes (checked
    # during conversion). Each destination receives at most `fanin` such buckets.
    receive_budget = max(1, buffer_size // 3) if receive_budget is None else receive_budget
    budget = min(buffer_size // len(layout.engine_offsets), receive_budget // fanin)
    owner_buckets = []
    for owner in sorted(by_owner):
        buckets: list[list[ParamInfo]] = [[]]
        used = 0
        for info in sorted(by_owner[owner], key=lambda item: item.name):
            if not 0 < info.size <= budget:
                raise ValueError(f"Expert {info.name} has {info.size} bytes, exceeding owner budget {budget}")
            if used + info.size > budget:
                buckets.append([])
                used = 0
            buckets[-1].append(info)
            used += info.size
        owner_buckets.append(buckets)
    return [
        [info for buckets in owner_buckets if index < len(buckets) for info in buckets[index]]
        for index in range(max(map(len, owner_buckets)))
    ]


def _bucket_by_size(infos, args, *, buffer_size: int | None = None):
    if not infos:
        return []
    buffer_size = args.update_weight_buffer_size if buffer_size is None else buffer_size
    buckets: list[list[ParamInfo]] = [[]]
    bucket_bytes = 0
    for info in infos:
        if ".experts." in info.name:
            tp_size = mpu.get_expert_tensor_parallel_world_size()
        else:
            tp_size = mpu.get_tensor_model_parallel_world_size()
        param_size = info.size * tp_size

        if bucket_bytes + param_size > buffer_size and buckets[-1]:
            buckets.append([])
            bucket_bytes = 0
        buckets[-1].append(info)
        bucket_bytes += param_size
    return buckets


def _load_to_gpu(bucket_infos, megatron_local_weights, vanilla_key_map, device, rank, merge_fn=None):
    """Materialize a bucket from the Actor weight source on the export device.

    No broadcast. When ``merge_fn`` is given (LoRA merge mode), each owned
    param is passed through it to fold in its LoRA adapter before the
    gather/convert pipeline.
    """
    params = []
    for info in bucket_infos:
        if rank == info.src_rank:
            vanilla_key = vanilla_key_map[info.name]
            if (
                isinstance(megatron_local_weights, CudaShardInputs)
                and merge_fn is None
                and info.name.endswith(PLE_TABLE_SUFFIX)
            ):
                # iter_ple_shards only reads the locked owner's rows. Cloning the entire table
                # here would undo the native streaming bound before its first HF shard is produced.
                cpu_tensor = megatron_local_weights.shards[vanilla_key].detach()
            else:
                cpu_tensor = megatron_local_weights[vanilla_key]
            gpu_tensor = cpu_tensor.to(device=device, non_blocking=_NON_BLOCKING)
            param = torch.nn.Parameter(gpu_tensor, requires_grad=False)
        else:
            param = torch.nn.Parameter(torch.empty(info.shape, dtype=info.dtype, device=device), requires_grad=False)
        for key, value in info.attrs.items():
            setattr(param, key, value)
        if merge_fn is not None and rank == info.src_rank:
            param = merge_fn(info, param, megatron_local_weights, device)
        params.append(param)
    device_module.synchronize()
    return params


def _pp_broadcast(bucket_infos, params):
    """PP-broadcast params in-place."""
    pp_size = mpu.get_pipeline_model_parallel_world_size()
    if pp_size <= 1:
        return
    handles = []
    pp_group = mpu.get_pipeline_model_parallel_group()
    pp_ranks = dist.get_process_group_ranks(pp_group)
    for info, param in zip(bucket_infos, params, strict=True):
        if info.src_rank in pp_ranks:
            handles.append(dist.broadcast(param, src=info.src_rank, group=pp_group, async_op=True))
    for handle in handles:
        handle.wait()


def _ep_broadcast(bucket_infos, params):
    """EP-broadcast expert params in-place."""
    ep_size = mpu.get_expert_model_parallel_world_size()
    if ep_size <= 1:
        return
    handles = []
    ep_group = mpu.get_expert_model_parallel_group()
    ep_ranks = dist.get_process_group_ranks(ep_group)
    rank = dist.get_rank()
    for info, param in zip(bucket_infos, params, strict=True):
        if ".experts." in info.name:
            src = info.src_rank if info.src_rank in ep_ranks else rank
            handles.append(dist.broadcast(param, src=src, group=ep_group, async_op=True))
    for handle in handles:
        handle.wait()


def _load_and_broadcast(bucket_infos, megatron_local_weights, vanilla_key_map, device, rank, merge_fn=None):
    """Load params from CPU dict, PP-broadcast, EP-broadcast.

    After this call every rank holds all params from all PP stages and all EP
    shards (still TP-sharded).  Mirrors the broadcast logic in
    ``HfWeightIteratorDirect._get_megatron_full_params``.

    LoRA adapters are merged at load time (before broadcast) so the merged base
    weight is what propagates to the non-owning PP/EP ranks.
    """
    params = _load_to_gpu(bucket_infos, megatron_local_weights, vanilla_key_map, device, rank, merge_fn=merge_fn)
    _pp_broadcast(bucket_infos, params)
    _ep_broadcast(bucket_infos, params)
    return params


def _broadcast_converted_bucket(
    bucket_infos, all_converted, device, phase_caches: tuple[dict, dict] | None = None, *, observe=None
):
    """Broadcast converted expert tensors across PP and EP groups.

    ``all_converted[i]`` is ``bridge_converter.convert()`` output for
    ``bucket_infos[i]`` on the owning rank, or ``None`` on non-owners.

    Two-phase NCCL broadcast: PP first, then EP.
    """
    rank = dist.get_rank()

    pp_size = mpu.get_pipeline_model_parallel_world_size()
    if pp_size > 1:
        all_converted = _broadcast_converted_phase(
            bucket_infos,
            all_converted,
            device,
            rank,
            group=mpu.get_pipeline_model_parallel_group(),
            plan_cache=phase_caches[0] if phase_caches is not None else None,
        )

    ep_size = mpu.get_expert_model_parallel_world_size()
    if ep_size > 1:
        all_converted = _broadcast_converted_phase(
            bucket_infos,
            all_converted,
            device,
            rank,
            group=mpu.get_expert_model_parallel_group(),
            plan_cache=phase_caches[1] if phase_caches is not None else None,
        )

    out: list[tuple[str, torch.Tensor]] = []
    for info, converted in zip(bucket_infos, all_converted, strict=True):
        if converted is not None:
            if observe is not None:
                observe(info.name, converted)
            out.extend(converted)
    return out


# dtype ↔ int encoding for NCCL metadata tensor
_DTYPE_TO_CODE = {
    torch.float32: 0,
    torch.float16: 1,
    torch.bfloat16: 2,
    torch.int32: 3,
    torch.int64: 4,
    torch.int8: 5,
    torch.uint8: 6,
    torch.float8_e4m3fn: 7,
    torch.float8_e5m2: 8,
}
if hasattr(torch, "float8_e8m0fnu"):
    _DTYPE_TO_CODE[torch.float8_e8m0fnu] = 9
_CODE_TO_DTYPE = {v: k for k, v in _DTYPE_TO_CODE.items()}


def _compute_slot_size(all_converted, bucket_infos):
    """Compute the fixed int count per slot for metadata encoding.

    Every slot (including empty ones) must use the same number of ints so that
    allreduce(SUM) aligns correctly across ranks.
    """
    max_ints = 2  # header: [src+1, n_tensors]
    for converted in all_converted:
        if converted is None:
            continue
        n = 2
        for name, tensor in converted:
            n += 1 + len(name.encode("utf-8")) + 1 + tensor.ndim + 1
        max_ints = max(max_ints, n)
    return max_ints


def _encode_metadata(all_converted, bucket_infos, group_ranks_set, rank, slot_size=0):
    """Encode converted tensor metadata into a fixed-width int64 tensor.

    Each slot occupies exactly ``slot_size`` ints (zero-padded), making the
    total length ``len(bucket_infos) * slot_size``.  This enables correct
    allreduce(SUM) when only one rank has data per slot.

    Format per slot (padded to slot_size):
      [src_rank+1, n_tensors, (name_len, *name_bytes, ndim, *shape, dtype_code) × N, 0...]
    Empty slots: all zeros.
    """
    if slot_size == 0:
        slot_size = _compute_slot_size(all_converted, bucket_infos)
    n_slots = len(bucket_infos)
    buf = [0] * (n_slots * slot_size)
    for i, (info, converted) in enumerate(zip(bucket_infos, all_converted)):
        base = i * slot_size
        if converted is None:
            continue
        src = info.src_rank if info.src_rank in group_ranks_set else rank
        pos = base
        buf[pos] = src + 1
        pos += 1
        buf[pos] = len(converted)
        pos += 1
        for name, tensor in converted:
            name_bytes = name.encode("utf-8")
            buf[pos] = len(name_bytes)
            pos += 1
            for b in name_bytes:
                buf[pos] = b
                pos += 1
            buf[pos] = tensor.ndim
            pos += 1
            for s in tensor.shape:
                buf[pos] = s
                pos += 1
            buf[pos] = _DTYPE_TO_CODE[tensor.dtype]
            pos += 1
    return torch.tensor(buf, dtype=torch.int64, device="cpu")


def _decode_metadata(meta_tensor, slot_size):
    """Decode fixed-width int64 metadata tensor back to per-slot results.

    Each slot occupies ``slot_size`` ints.  src_rank is stored as src_rank+1; 0
    means empty slot.
    """
    data = meta_tensor.tolist()
    n_slots = len(data) // slot_size
    slots = []
    for i in range(n_slots):
        base = i * slot_size
        src_encoded = data[base]
        n_tensors = data[base + 1]
        if src_encoded == 0:
            slots.append(None)
            continue
        src = src_encoded - 1
        pos = base + 2
        tensors_meta = []
        for _ in range(n_tensors):
            name_len = data[pos]
            pos += 1
            name_bytes = bytes(data[pos : pos + name_len])
            pos += name_len
            name = name_bytes.decode("utf-8")
            ndim = data[pos]
            pos += 1
            shape = tuple(data[pos : pos + ndim])
            pos += ndim
            dtype_code = data[pos]
            pos += 1
            tensors_meta.append((name, shape, _CODE_TO_DTYPE[dtype_code]))
        slots.append((src, tensors_meta))
    return slots


def _broadcast_converted_phase(bucket_infos, all_converted, device, rank, group, plan_cache: dict | None = None):
    """Single-group broadcast of converted tensors using only NCCL.

    1. MAX agrees on slot size and (when caching) whether any rank needs a refresh.
    2. On refresh, SUM merges non-overlapping metadata contributions. Warm
       caches skip this large exchange and reuse CPU descriptors and byte sizes.
    3. Fresh data buffers are broadcast from their owners on every call.
    """
    group_ranks = dist.get_process_group_ranks(group)
    group_ranks_set = set(group_ranks)

    # Cache only CPU descriptors, never tensors, process groups or Work handles.
    # Ownership/schema/topology changes must invalidate on EVERY group member;
    # piggyback the miss bit on the existing size MAX, keeping collective order.
    signature = (
        tuple(group_ranks),
        rank,
        tuple(
            (
                info.src_rank,
                None if converted is None else tuple((name, tuple(t.shape), t.dtype) for name, t in converted),
            )
            for info, converted in zip(bucket_infos, all_converted, strict=True)
        ),
    )
    cache_hit = plan_cache is not None and plan_cache.get("signature") == signature
    local_size = plan_cache["local_size"] if cache_hit else _compute_slot_size(all_converted, bucket_infos)
    if plan_cache is None:
        slot_size_t = torch.tensor([local_size], dtype=torch.int64, device=device)
        dist.all_reduce(slot_size_t, op=dist.ReduceOp.MAX, group=group)
        slot_size = slot_size_t.item()
        refresh = True
    else:
        agreement = torch.tensor([local_size, int(not cache_hit)], dtype=torch.int64, device=device)
        dist.all_reduce(agreement, op=dist.ReduceOp.MAX, group=group)
        # Replaces the pre-existing scalar D2H synchronization; no extra sync.
        slot_size, refresh = agreement.cpu().tolist()

    if refresh:
        local_meta_tensor = _encode_metadata(all_converted, bucket_infos, group_ranks_set, rank, slot_size)
        meta_buf = local_meta_tensor.to(device)
        dist.all_reduce(meta_buf, op=dist.ReduceOp.SUM, group=group)
        merged_slots = _decode_metadata(meta_buf.cpu(), slot_size)
        src_to_slots: dict[int, list] = {}
        src_bytes: dict[int, int] = {}
        element_sizes = {dtype: torch.empty(0, dtype=dtype).element_size() for dtype in _DTYPE_TO_CODE}
        for i, slot in enumerate(merged_slots):
            if slot is None:
                continue
            src, param_meta = slot
            sized_meta = [
                (name, shape, dtype, element_sizes[dtype] * torch.Size(shape).numel())
                for name, shape, dtype in param_meta
            ]
            src_to_slots.setdefault(src, []).append((i, sized_meta))
            src_bytes[src] = src_bytes.get(src, 0) + sum(entry[3] for entry in sized_meta)
        if plan_cache is not None:
            plan_cache.update(signature=signature, local_size=local_size, slots=src_to_slots, sizes=src_bytes)
    else:
        src_to_slots = plan_cache["slots"]
        src_bytes = plan_cache["sizes"]

    result = list(all_converted)
    handles = []
    unpack_tasks: list[tuple[int, torch.Tensor, list[tuple[int, list]]]] = []

    for src, slot_list in src_to_slots.items():
        is_owner = rank == src
        total_bytes = src_bytes[src]

        if is_owner:
            parts = []
            for i, param_meta in slot_list:
                for j, (_name, _shape, _dtype, _n_bytes) in enumerate(param_meta):
                    parts.append(all_converted[i][j][1].contiguous().flatten().view(torch.uint8))
            buf = torch.cat(parts).to(device) if parts else torch.empty(0, dtype=torch.uint8, device=device)
        else:
            buf = torch.empty(total_bytes, dtype=torch.uint8, device=device)

        if total_bytes:
            handles.append(dist.broadcast(buf, src=src, group=group, async_op=True))
        unpack_tasks.append((src, buf, slot_list))

    for h in handles:
        h.wait()

    # Unpack buffers back into named tensors
    for src, buf, slot_list in unpack_tasks:
        is_owner = rank == src
        offset = 0
        for i, param_meta in slot_list:
            tensors: list[tuple[str, torch.Tensor]] = []
            for j, (name, shape, dtype, n_bytes) in enumerate(param_meta):
                if is_owner:
                    tensor = all_converted[i][j][1]
                else:
                    tensor = buf[offset : offset + n_bytes].view(dtype).reshape(shape)
                offset += n_bytes
                tensors.append((name, tensor))
            result[i] = tensors

    return result


def _synchronize_fusion_groups(local_groups: list[tuple[str, ...]]) -> tuple[tuple[str, ...], ...]:
    # A group may be declared on just the stage that owns its weights. Every
    # sender needs the same bucket boundaries to execute collectives in order.
    rank_groups = [local_groups]
    if dist.is_initialized() and dist.get_world_size() > 1:
        group = get_gloo_group()
        rank_groups = [None] * dist.get_world_size(group)
        dist.all_gather_object(rank_groups, local_groups, group=group)

    groups = sorted({tuple(sorted(group)) for rank in rank_groups for group in rank})
    fragments = [fragment for group in groups for fragment in group]
    if len(fragments) != len(set(fragments)):
        raise ValueError("A weight name fragment can only appear once across declared fused weight groups")
    return tuple(groups)


def _chunk_with_mla_pairing(
    named_params, chunk_size, *, extra_fused_groups: tuple[tuple[str, ...], ...], yield_large_singletons=False
):
    """Chunk weights by size while keeping fused weight pairs together.

    SGLang fuses ``q_a_proj`` + ``kv_a_proj_with_mqa`` into
    ``fused_qkv_a_proj_with_mqa``, and the DSv4 compressor's ``wkv`` + ``wgate``
    into one param, each via a per-call cache dict. Every chunk triggers a
    separate ``load_weights`` call, so both halves **must** be in the same chunk
    -- DSv4 even asserts its cache is empty when the call ends. Models can
    declare additional fused groups that must be complete in each update.

    Strategy: buffer any unpaired half and flush it together with its partner
    when the partner arrives.  All other weights pass through to the normal
    size-based chunking logic.
    """
    bucket: list[tuple[str, torch.Tensor]] = []
    bucket_size = 0
    pending_pairs: OrderedDict[str, list[tuple[str, torch.Tensor]]] = OrderedDict()
    pending_members: dict[str, set[str]] = {}

    for name, tensor in named_params:
        pair_key = _fused_pair_key(name)
        required_parts = 2
        matches = [
            (len(fragment), index, fragment)
            for index, group in enumerate(extra_fused_groups)
            for fragment in group
            if fragment in name
        ]
        if matches:
            _, index, fragment = max(matches)
            pair_key = name.replace(fragment, f"{_PAIR_SENTINEL}declared:{index}{_PAIR_SENTINEL}", 1)
            required_parts = len(extra_fused_groups[index])
            members = pending_members.setdefault(pair_key, set())
            if fragment in members:
                raise ValueError(f"Duplicate member of a declared fused weight group: {name}")
            members.add(fragment)

        if pair_key is not None:
            parts = pending_pairs.setdefault(pair_key, [])
            parts.append((name, tensor))
            if len(parts) < required_parts:
                del parts, tensor
                continue
            items = pending_pairs.pop(pair_key)
            pending_members.pop(pair_key, None)
            del parts
        else:
            items = [(name, tensor)]

        item_bytes = sum(weight.nbytes for _, weight in items)
        if bucket and bucket_size + item_bytes >= chunk_size:
            yield bucket
            bucket = []
            bucket_size = 0
        bucket.extend(items)
        bucket_size += item_bytes
        del items

        # Retained quantized export sends large ordinary tensors before asking
        # Bridge to allocate the next one. Fused dependencies stay together.
        large_singleton = (
            yield_large_singletons
            and len(bucket) == 1
            and tensor.dtype == torch.bfloat16
            and 2 * bucket_size >= chunk_size
        )
        del tensor
        if bucket_size >= chunk_size or large_singleton:
            yield bucket
            bucket = []
            bucket_size = 0

    for pair_key, parts in pending_pairs.items():
        if pair_key in pending_members:
            raise ValueError(f"Incomplete declared fused weight group: {[name for name, _ in parts]}")
        for name, tensor in parts:
            if dist.get_rank() == 0:
                logger.warning("[Bridge Export] Unpaired fused weight: %s (pair_key=%r)", name, pair_key)
            obj_size = tensor.nbytes
            if bucket and (bucket_size + obj_size) >= chunk_size:
                yield bucket
                bucket = []
                bucket_size = 0
            bucket.append((name, tensor))
            bucket_size += obj_size

    if bucket:
        yield bucket
