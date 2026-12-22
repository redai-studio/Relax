# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Replace routed experts on existing Megatron training ranks."""

import gc
import os
import tempfile
import time
from copy import copy
from types import SimpleNamespace
from typing import NamedTuple

import torch
import torch.distributed as dist
from megatron.core import dist_checkpointing
from megatron.core import parallel_state as mpu
from megatron.core.distributed import DistributedDataParallel
from megatron.core.optimizer import get_megatron_optimizer
from megatron.core.optimizer.optimizer import ChainedOptimizer, MegatronOptimizer
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.moe.experts import TEGroupedMLP
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher
from torch.distributed.checkpoint import CheckpointException

from relax.backends.megatron.checkpoint_metadata import _collective_checkpoint_probe
from relax.hot_tune.megatron.optimizer import skip_unsharded_hdo_init
from relax.hot_tune.protocol import PreparedUpdate, UpdatePlan
from relax.utils.distributed_utils import get_gloo_group
from relax.utils.training.tensor_backuper import TensorBackuper

from .resident_cp import available_cp_sizes, validate_resident_cp


class _ExpertLayout(NamedTuple):
    groups: ProcessGroupCollection
    indices: list[int]
    experts: torch.nn.ModuleList | list[TEGroupedMLP]
    dispatchers: list[MoEAlltoAllTokenDispatcher]
    bindings: DistributedDataParallel | SimpleNamespace
    optimizer: MegatronOptimizer


def _parameter_storage(params):
    return tuple((id(param), param.data_ptr()) for param in params)


def _buffer_storage(buffers):
    return tuple((buf.param_data.data_ptr(), buf.grad_data.data_ptr()) for buf in buffers)


class ResidentExpertParallel:
    def __init__(self, actor):
        args = actor.args
        (outer,) = actor.model
        config = outer.config
        ddp = outer.ddp_config
        self.stage = mpu.get_pipeline_model_parallel_rank()
        self.stage_size = dist.get_world_size(get_gloo_group()) // args.pipeline_model_parallel_size
        self.dynamic_cp = getattr(args, "dynamic_context_parallel", False)
        if self.dynamic_cp:
            validate_resident_cp(args, config)
            if args.sft_updates.get("resident_context_parallel"):
                raise ValueError("Use the resident expert target for combined CP and EP updates")
        self.cp = args.context_parallel_size
        self.cp_options = available_cp_sizes(self.cp) if self.dynamic_cp else [self.cp]
        if (
            not isinstance(outer, DistributedDataParallel)
            or not isinstance(actor.optimizer, ChainedOptimizer)
            or len(actor.optimizer.chained_optimizers) != 2
            or not args.bf16
            or args.fp8
            or args.lora_rank
            or args.save
            or args.load != args.hf_checkpoint
            or args.offload_train
            or args.kl_coef
            or args.use_kl_loss
            or args.opd_teacher_load
            or (not self.dynamic_cp and args.context_parallel_size != 1)
            or args.expert_tensor_parallel_size != 1
            or not ddp.use_distributed_optimizer
            or ddp.use_megatron_fsdp
            or ddp.num_distributed_optimizer_instances != 1
            or ddp.overlap_grad_reduce
            or ddp.overlap_param_gather
            or ddp.delay_wgrad_compute
            or config.moe_token_dispatcher_type != "alltoall"
            or config.moe_shared_expert_overlap
            or config.moe_megakernel_backend is not None
            or config.cuda_graph_impl not in (None, "none")
            or config.moe_aux_loss_coeff != 0
            or config.moe_z_loss_coeff
            or config.moe_router_enable_expert_bias
            or config.log_moe_overload_factor
            or config.moe_router_load_balancing_type not in ("aux_loss", "none")
        ):
            raise ValueError("Resident EP requires an eager BF16 all-to-all SFT layout without DDP overlap")

        self.actor = actor
        option = args.sft_updates["resident_expert_parallel"]
        if option is not True and (
            not isinstance(option, dict)
            or set(option) - {"gpu_reshard", "cache_layouts", "prewarm_half_world"}
            or any(type(value) is not bool for value in option.values())
        ):
            raise ValueError(
                "resident_expert_parallel expects true or boolean gpu_reshard, cache_layouts and prewarm_half_world"
            )
        self.gpu_reshard = isinstance(option, dict) and option.get("gpu_reshard") is True
        self.cache_layouts = isinstance(option, dict) and option.get("cache_layouts", False)
        self.layouts = {}
        self.layout_buffers = {}
        self.unused_layouts = set()
        prewarm_half_world = isinstance(option, dict) and option.get("prewarm_half_world", False)
        if prewarm_half_world and not self.cache_layouts:
            raise ValueError("Prewarming EP requires retained expert layouts")
        self.outer = outer
        self.layers = [layer for layer in outer.modules() if isinstance(layer, MoELayer)]
        if not self.layers or not all(isinstance(layer.experts, TEGroupedMLP) for layer in self.layers):
            raise ValueError("Resident EP requires TE grouped experts")
        # Preserve actual pipeline partners, including non-contiguous rank layouts.
        pp_ranks = dist.get_process_group_ranks(mpu.get_pipeline_model_parallel_group())
        columns = [None] * dist.get_world_size(get_gloo_group())
        dist.all_gather_object(columns, tuple(pp_ranks), group=get_gloo_group())
        self.stages = list(zip(*sorted(set(columns)), strict=True))
        if any(len(stage) != self.stage_size for stage in self.stages):
            raise ValueError("Resident EP requires a rectangular pipeline rank layout")
        self.stage_ranks = self.stages[self.stage]
        self.ep = mpu.get_expert_model_parallel_world_size()
        self.num_experts = config.num_moe_experts
        self.dense_optimizer = actor.optimizer.chained_optimizers[0]
        self.inactive_pinned_storage = []
        expert_params = {p for layer in self.layers for p in layer.experts.parameters()}
        self.dense_grad_accs = [
            acc for p, acc in zip(outer.params_with_grad, outer.grad_accs, strict=True) if p not in expert_params
        ]
        self.dense_params = [p for p in outer.params_with_grad if p not in expert_params]
        self.dense_storage = _parameter_storage(self.dense_params)
        self.dense_buffers = _buffer_storage(outer.buffers)
        dense_parameters = [(name, param) for name, param in outer.named_parameters() if param not in expert_params]
        self.dense_weights = TensorBackuper.create(lambda: iter(dense_parameters), single_tag=None)
        self.dense_weights.backup("initial")
        self.initial_steps = actor.opt_param_scheduler.num_steps
        self.base_groups = ProcessGroupCollection.use_mpu_process_groups(
            ["tp", "pp", "cp", "dp", "dp_cp", "ep", "expt_tp", "tp_ep", "tp_ep_pp", "expt_dp", "mp", "intra_dist_opt"]
        )
        self.groups = {self.ep: self.base_groups}
        self.expert_gloo = {self.ep: mpu._EXPERT_DATA_PARALLEL_GROUP_GLOO}
        if self.gpu_reshard:
            self.expert_weight_bank = self._capture_expert_weights()
        else:
            initial_path = [None]
            self.snapshot_dir = None
            if dist.get_rank(get_gloo_group()) == 0:
                from relax.hot_tune.megatron.state import control_directory

                self.snapshot_dir = tempfile.TemporaryDirectory(prefix="relax-sft-ep-", dir=control_directory(args))
                initial_path[0] = self.snapshot_dir.name
            dist.broadcast_object_list(initial_path, src=0, group=get_gloo_group())
            self.snapshot_path = initial_path[0]
            _collective_checkpoint_probe(lambda: os.stat(self.snapshot_path) is not None)
            dist_checkpointing.save(self._state([layer.experts for layer in self.layers]), self.snapshot_path)
        expert_bindings = SimpleNamespace(
            expert_parallel_buffers=outer.expert_parallel_buffers,
            expert_parallel_bucket_groups=outer.expert_parallel_bucket_groups,
            param_to_bucket_group={p: outer.param_to_bucket_group[p] for p in expert_params},
            params_with_grad=[p for p in outer.params_with_grad if p in expert_params],
            grad_accs=[
                acc for p, acc in zip(outer.params_with_grad, outer.grad_accs, strict=True) if p in expert_params
            ],
            full_param_layout=SimpleNamespace(
                layouts={
                    key: layout for key, layout in outer.full_param_layout.layouts.items() if key.is_expert_parallel
                }
            ),
        )
        self.active_layout = _ExpertLayout(
            self.base_groups,
            self.layers[0].local_expert_indices,
            [layer.experts for layer in self.layers],
            [layer.token_dispatcher for layer in self.layers],
            expert_bindings,
            actor.optimizer.chained_optimizers[-1],
        )
        if self.cache_layouts:
            self.layouts[self.ep] = self.active_layout
            self.layout_buffers[self.ep] = _buffer_storage(outer.expert_parallel_buffers)
        args._sft_resident_ep_size = self.ep
        if self.dynamic_cp:
            args._sft_resident_cp_size = self.cp
            args._sft_trial.cp_microbatches = 0
        if prewarm_half_world and self.stage_size // 2 != self.ep:
            size, _ = self._parse_layout(self.stage_size // 2)
            timings = {}
            layout = self._build(size, timings)
            if reserve_cpu_grads := getattr(layout.optimizer.optimizer, "reserve_cpu_grad_storage", None):
                started = time.monotonic()
                reserve_cpu_grads()
                timings["hdo_cpu_grad_reserve_s"] = time.monotonic() - started
            self.layouts[size] = layout
            self.layout_buffers[size] = _buffer_storage(layout.bindings.expert_parallel_buffers)
            self.unused_layouts.add(size)
            stats = args._sft_trial.timings
            if stats is not None:
                stats["prewarm_experts"] = timings

    def _state(self, experts):
        metadata = {"dp_cp_group": mpu.get_data_parallel_group(with_context_parallel=True)}
        state = {}
        for i, module in enumerate(experts):
            values = module.sharded_state_dict(prefix=f"stage{self.stage}.layer{i}.", metadata=metadata)
            # Fine-tuning BF16 needs the routed weights. A newly constructed
            # grouped module already owns its layout-specific TE extra state.
            state[str(i)] = {
                key: value for key, value in values.items() if not key.rsplit(".", 1)[-1].startswith("_extra_state")
            }
        return state

    @staticmethod
    def _linear_weights(experts):
        for module in experts:
            for linear in (module.linear_fc1, module.linear_fc2):
                weights = [getattr(linear, f"weight{i}", None) for i in range(module.num_local_experts)]
                if set(weights) != set(linear.parameters(recurse=False)):
                    raise ValueError("GPU expert reshard requires per-expert weights without bias")
                yield weights

    @torch.no_grad()
    def _capture_expert_weights(self):
        self.source_indices = self._expert_owners(self.layers[0].local_expert_indices)
        bank = []
        for weights in self._linear_weights(layer.experts for layer in self.layers):
            reference = weights[0]
            host = torch.empty((len(weights), *reference.shape), dtype=reference.dtype, pin_memory=True, device="cpu")
            torch._foreach_copy_(list(host.unbind()), weights, non_blocking=True)
            bank.append(host)
        torch.cuda.synchronize()
        return bank

    def _expert_owners(self, indices: list[int]) -> list[list[int]]:
        rows = [None] * dist.get_world_size(get_gloo_group())
        dist.all_gather_object(rows, list(indices), group=get_gloo_group())
        owners = [rows[rank] for rank in self.stage_ranks]
        if {index for row in owners for index in row} != set(range(self.num_experts)):
            raise ValueError("Incomplete expert partition")
        return owners

    @torch.no_grad()
    def _transfer_expert_weights(self, experts, size):
        group = self.groups[size].ep
        count = self.num_experts // size
        first = group.rank() * count
        destinations = self._expert_owners(list(range(first, first + count)))
        rank = self.stage_ranks.index(dist.get_rank(get_gloo_group()))
        # Every rank computes the same transfers. Prefer an existing local copy,
        # otherwise read one replica of the initial expert from its owner.
        owners = [[] for _ in range(self.num_experts)]
        for source, indices in enumerate(self.source_indices):
            for index in indices:
                owners[index].append(source)
        transfers = {}
        for dest, indices in enumerate(destinations):
            for slot, index in enumerate(indices):
                replicas = owners[index]
                source = dest if dest in replicas else replicas[dest % len(replicas)]
                if rank in (source, dest):
                    transfers.setdefault((source, dest), []).append((self.source_indices[source].index(index), slot))
        for targets, host in zip(self._linear_weights(experts), self.expert_weight_bank, strict=True):
            local = host.to(device=targets[0].device, non_blocking=True)
            operations = []
            received = []
            for (source, dest), slots in transfers.items():
                if source == dest:
                    for src, dst in slots:
                        targets[dst].copy_(local[src])
                elif source == rank:
                    payload = torch.stack([local[src] for src, _ in slots])
                    operations.append(dist.P2POp(dist.isend, payload, self.stage_ranks[dest], group=dist.group.WORLD))
                else:
                    payload = local.new_empty((len(slots), *local.shape[1:]))
                    operations.append(
                        dist.P2POp(dist.irecv, payload, self.stage_ranks[source], group=dist.group.WORLD)
                    )
                    received.append((payload, slots))
            if operations:
                for work in dist.batch_isend_irecv(operations):
                    work.wait()
            for payload, slots in received:
                for block, (_, dst) in zip(payload.unbind(), slots, strict=True):
                    targets[dst].copy_(block)
        torch.cuda.synchronize()

    def _parse_layout(self, candidate):
        ep, cp = candidate, self.cp
        if isinstance(candidate, dict) and self.dynamic_cp and candidate and candidate.keys() <= {"ep", "cp"}:
            ep = candidate.get("ep", self.ep)
            cp = candidate.get("cp", self.cp)
        if (
            type(ep) is not int
            or ep < 1
            or self.stage_size % ep
            or self.num_experts % ep
            or type(cp) is not int
            or cp not in self.cp_options
        ):
            raise ValueError(
                "EP must divide both the rank count and expert count. CP must have a matching prebuilt group"
            )
        return ep, cp

    def plan(self, candidate):
        try:
            self._parse_layout(candidate)
        except ValueError as error:
            reason = str(error)
        else:
            reason = ""
        return UpdatePlan(
            level=4,
            artifacts=(),
            preserves_weights=False,
            preserves_gradients=False,
            preserves_optimizer=False,
            rebuilds_training_state=True,
            supported=not reason,
            reason=reason,
        )

    def _groups(self, size):
        if size not in self.groups:
            rank = dist.get_rank(get_gloo_group())
            groups = copy(self.base_groups)
            replicas = self.stage_size // size
            # Every worker creates the same groups in the same order, but
            # expert and expert-DP collectives never span pipeline stages.
            for stage in self.stages:
                for replica in range(replicas):
                    members = stage[replica * size : (replica + 1) * size]
                    group = dist.new_group(list(members))
                    if rank in members:
                        groups.ep = groups.tp_ep = group
                for start in range(size):
                    members = stage[start::size]
                    group = dist.new_group(list(members))
                    group_gloo = (
                        dist.new_group(list(members), backend="gloo")
                        if self.actor.args.use_gloo_process_groups
                        else None
                    )
                    if rank in members:
                        groups.expt_dp = group
                        self.expert_gloo[size] = group_gloo
            if len(self.stages) == 1:
                groups.tp_ep_pp = groups.tp_ep
            else:
                for replica in range(replicas):
                    members = [
                        rank_id for stage in self.stages for rank_id in stage[replica * size : (replica + 1) * size]
                    ]
                    group = dist.new_group(members)
                    if rank in members:
                        groups.tp_ep_pp = group
            self.groups[size] = groups
        return self.groups[size]

    @torch.no_grad()
    def _build(self, size, timings):
        # Retired DDP hooks can keep whole expert buffers alive in cycles.
        if not self.cache_layouts:
            gc.collect()
        started = time.monotonic()
        groups = self._groups(size)
        timings["groups_s"] = time.monotonic() - started
        config = copy(self.outer.config)
        config.expert_model_parallel_size = size
        config.perform_initialization = False
        count = self.num_experts // size
        first = groups.ep.rank() * count
        indices = list(range(first, first + count))
        experts = dispatchers = donor = None

        def allocate():
            nonlocal experts, dispatchers, donor
            started = time.monotonic()
            experts = torch.nn.ModuleList(
                layer.submodules.experts(count, config, pg_collection=groups) for layer in self.layers
            )
            dispatchers = [
                MoEAlltoAllTokenDispatcher(count, indices, config=config, pg_collection=groups) for _ in self.layers
            ]
            torch.cuda.synchronize()
            timings["expert_model_s"] = time.monotonic() - started
            started = time.monotonic()
            # The Ray training boundary runs under no_grad, while native DDP
            # discovers each parameter's AccumulateGrad node during construction.
            with torch.enable_grad():
                donor = DistributedDataParallel(config, copy(self.outer.ddp_config), experts, pg_collection=groups)
            torch.cuda.synchronize()
            timings["expert_ddp_s"] = time.monotonic() - started

        _collective_checkpoint_probe(allocate)

        started = time.monotonic()
        _collective_checkpoint_probe(lambda: self._restore_experts(experts, size))
        timings["expert_load_s"] = time.monotonic() - started
        started = time.monotonic()
        with skip_unsharded_hdo_init(
            self.actor.args.optimizer_cpu_offload,
            direct_cpu_copy=True,
            timings=timings,
            reusable_pinned_storage=self.inactive_pinned_storage,
        ):
            chain = get_megatron_optimizer(
                self.dense_optimizer.config, [donor], use_gloo_process_groups=False, pg_collection=groups
            )
        new_expert = chain.chained_optimizers[-1]
        if not new_expert.get_parameters():
            raise RuntimeError("No optimizer shards were created for the new expert layout")
        timings["expert_optimizer_s"] = time.monotonic() - started
        return _ExpertLayout(groups, indices, experts, dispatchers, donor, new_expert)

    @torch.no_grad()
    def _restore_experts(self, experts, size):
        if self.gpu_reshard:
            self._transfer_expert_weights(experts, size)
            return
        try:
            state = dist_checkpointing.load(self._state(experts), self.snapshot_path, strict="raise_all")
        except CheckpointException as error:
            raise RuntimeError("Unable to restore the routed expert shards") from error
        for i, module in enumerate(experts):
            values = {
                k.removeprefix(f"stage{self.stage}.layer{i}."): v
                for k, v in state[str(i)].items()
                if not k.rsplit(".", 1)[-1].startswith("_extra_state")
            }
            values.update(
                (k, v) for k, v in module.state_dict().items() if k.rsplit(".", 1)[-1].startswith("_extra_state")
            )
            module.load_state_dict(values, strict=True)
        torch.cuda.synchronize()

    @torch.no_grad()
    def _activate(self, size, candidate, timings):
        groups, indices, experts, dispatchers, donor, new_expert = candidate
        started = time.monotonic()
        self.dense_weights.restore("initial")
        self.dense_optimizer.reload_model_params()
        for layer, expert, dispatcher in zip(self.layers, experts, dispatchers, strict=True):
            layer.ep_group = groups.ep
            layer.tp_ep_group = groups.tp_ep
            layer.num_local_experts = len(indices)
            layer.local_expert_indices = indices
            layer.experts = expert
            layer.token_dispatcher = dispatcher
            layer._training_token_dispatcher = dispatcher
        outer = self.outer
        outer.ep_group = groups.ep
        outer.expt_dp_group = outer.intra_expt_dp_group = groups.expt_dp
        outer.expert_parallel_buffers = donor.expert_parallel_buffers
        outer.expert_parallel_bucket_groups = donor.expert_parallel_bucket_groups
        outer.param_to_bucket_group = {
            **{p: outer.param_to_bucket_group[p] for p in self.dense_params},
            **donor.param_to_bucket_group,
        }
        outer.params_with_grad = self.dense_params + donor.params_with_grad
        outer.grad_accs = self.dense_grad_accs + donor.grad_accs
        outer.full_param_layout.layouts.update(donor.full_param_layout.layouts)
        # With communication overlap disabled, the donor's backward hooks use
        # the same expert buckets and only accumulate into the expert main grads.
        retired_storage = {}
        if not self.cache_layouts and new_expert is not self.active_layout.optimizer:
            old_expert = self.actor.optimizer.chained_optimizers[-1].optimizer
            for master in getattr(old_expert, "gpu_params_map_cpu_copy", {}).values():
                storage = master.untyped_storage()
                if storage.data_ptr() not in retired_storage:
                    elements = storage.nbytes() // master.element_size()
                    retired_storage[storage.data_ptr()] = master.as_strided((elements,), (1,), storage_offset=0)
        # Training callbacks can retain the original chain. Keep its identity
        # while replacing the expert child and the donor DDP references.
        optimizer = self.actor.optimizer
        replacement = ChainedOptimizer([self.dense_optimizer, new_expert])
        optimizer.chained_optimizers[:] = replacement.chained_optimizers
        optimizer.model_chunks = replacement.model_chunks
        if retired_storage:
            self.inactive_pinned_storage = list(retired_storage.values())
        scheduler = self.actor.opt_param_scheduler
        scheduler.num_steps = self.initial_steps
        scheduler.step(0)
        mpu._EXPERT_MODEL_PARALLEL_GROUP = groups.ep
        mpu._EXPERT_MODEL_PARALLEL_RANKS = dist.get_process_group_ranks(groups.ep)
        mpu._EXPERT_TENSOR_AND_MODEL_PARALLEL_GROUP = groups.tp_ep
        mpu._EXPERT_TENSOR_MODEL_PIPELINE_PARALLEL_GROUP = groups.tp_ep_pp
        mpu._EXPERT_DATA_PARALLEL_GROUP = groups.expt_dp
        mpu._INTRA_PARTIAL_EXPERT_DATA_PARALLEL_GROUP = groups.expt_dp
        mpu._EXPERT_DATA_PARALLEL_GROUP_GLOO = self.expert_gloo[size]
        mpu._INTRA_PARTIAL_EXPERT_DATA_PARALLEL_GROUP_GLOO = self.expert_gloo[size]
        mpu.set_expert_model_parallel_world_size(size)
        mpu.set_expert_model_parallel_rank(groups.ep.rank())
        outer.config.expert_model_parallel_size = size
        self.actor.args.expert_model_parallel_size = size
        self.ep = size
        self.active_layout = candidate
        self.actor.args._sft_resident_ep_size = size
        timings["bind_s"] = time.monotonic() - started

    def _stage(self, size, timings):
        layout = self.active_layout if size == self.ep else self.layouts.get(size)
        timings["expert_buffers_reused"] = layout is not None
        if layout is None:
            return self._build(size, timings)
        if size in self.unused_layouts:
            timings.update(
                groups_s=0.0, expert_model_s=0.0, expert_ddp_s=0.0, expert_load_s=0.0, expert_optimizer_s=0.0
            )
            return layout
        return self._reload_layout(layout, size, timings)

    def _reload_layout(self, layout, size, timings):
        timings.update(groups_s=0.0, expert_model_s=0.0, expert_ddp_s=0.0)
        started = time.monotonic()
        _collective_checkpoint_probe(lambda: self._restore_experts(layout.experts, size))
        timings["expert_load_s"] = time.monotonic() - started
        started = time.monotonic()
        layout.optimizer.reload_model_params()
        timings["expert_optimizer_s"] = time.monotonic() - started
        return layout

    def prepare(self, candidate):
        ep, cp = self._parse_layout(candidate)
        previous_ep, previous_cp = self.ep, self.cp
        previous_cached = previous_ep in self.layouts
        timings = {}
        compile_baseline = self.actor.sft_topology_snapshot()["torch_compile"]
        cached_buffers = (
            _buffer_storage(self.outer.expert_parallel_buffers) if ep == self.ep else self.layout_buffers.get(ep)
        )
        prepared = [] if ep == self.ep else [self._stage(ep, timings)]

        def set_cp(size):
            self.cp = size
            if self.dynamic_cp:
                self.actor.args._sft_resident_cp_size = size

        def commit():
            layout = prepared.pop() if prepared else self._stage(ep, timings)
            self._activate(ep, layout, timings)
            self.unused_layouts.discard(ep)
            set_cp(cp)
            if self.cache_layouts:
                self.layouts[ep] = layout
                self.layout_buffers[ep] = _buffer_storage(self.outer.expert_parallel_buffers)

        def rollback():
            restore_timings = {}
            if previous_cached:
                layout = self._reload_layout(self.layouts[previous_ep], previous_ep, restore_timings)
            else:
                layout = self._build(previous_ep, restore_timings)
            self._activate(previous_ep, layout, restore_timings)
            set_cp(previous_cp)

        def witness():
            live_experts = {p for layer in self.layers for p in layer.experts.parameters()}
            actual_dense = [p for p in self.outer.params_with_grad if p not in live_experts]
            dense_reused = (
                self.dense_storage == _parameter_storage(actual_dense)
                and self.dense_buffers == _buffer_storage(self.outer.buffers)
                and self.actor.optimizer.chained_optimizers[0] is self.dense_optimizer
            )
            reused_expert_buffers = cached_buffers == _buffer_storage(self.outer.expert_parallel_buffers)
            actual_ep = mpu.get_expert_model_parallel_group().size()
            local_experts = self.num_experts // actual_ep
            actual_cp = (
                mpu.get_dynamic_data_context_parallel_groups(group_size=cp).size()
                if self.dynamic_cp
                else mpu.get_context_parallel_world_size()
            )
            cp_executed = not self.dynamic_cp or self.actor.args._sft_trial.cp_microbatches > 0
            compile_stats = self.actor.sft_topology_snapshot()["torch_compile"]
            return {
                "executed": (
                    actual_ep == ep
                    and actual_cp == cp
                    and cp_executed
                    and all(len(layer.local_expert_indices) == local_experts for layer in self.layers)
                    and dense_reused
                    and (cached_buffers is None or reused_expert_buffers)
                    and self.actor.args._sft_trial.optimizer_ok
                ),
                "ep": actual_ep,
                "effective_cp": actual_cp,
                "local_experts": local_experts,
                "pid": os.getpid(),
                "dense_storage_reused": dense_reused,
                "expert_storage_reused": reused_expert_buffers,
                "cuda_allocated_bytes": torch.cuda.memory_allocated(),
                "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "torch_compile": {key: value - compile_baseline[key] for key, value in compile_stats.items()},
                "switch_s": sum(
                    timings[key]
                    for key in (
                        "groups_s",
                        "expert_model_s",
                        "expert_ddp_s",
                        "expert_load_s",
                        "expert_optimizer_s",
                        "bind_s",
                    )
                ),
                **timings,
            }

        return PreparedUpdate(
            identity=f"ep={ep},cp={cp}",
            commit=commit,
            rollback=rollback,
            witness=witness,
        )
