# Copyright (c) 2026 Relax Authors. All Rights Reserved.
#
# Train-state offload / reload for Megatron actors during colocate sleep/wake.
#
# Two interchangeable implementations are provided and selected at construction
# time by whether the ``torch_memory_saver`` (TMS) hook ``.so`` is LD_PRELOAD'ed
# — NOT by the accelerator vendor:
#
#   * TMS path (:class:`_TmsOffloadStrategy`): ``torch_memory_saver.pause()`` /
#     ``resume()``. TMS is semantically blind and backs up the *entire* runtime
#     memory pool via VMM. Works only when the hook ``.so`` is preloaded and the
#     allocator supports it.
#   * Selective path (:class:`_SelectiveOffloadStrategy`): application-level selective
#     offload — only the *live* train state (model param flat buffers + optimizer
#     master params / Adam state) is copied to CPU; gradients and recomputable
#     activations are just released, and ``empty_cache()`` returns the freed pages
#     to the driver. Pure PyTorch storage ops, hardware-neutral, and the only safe
#     option when TMS is unavailable (e.g. when expandable_segments is enabled).
#
# The public :class:`MegatronTrainStateOffloader` hides the choice behind a
# uniform ``offload()`` / ``reload()`` / ``disable_during_update()`` interface, so
# the actor's ``sleep()`` / ``wake_up()`` / ``update_weights()`` never touch TMS
# nor the Megatron buffer internals directly.
#
# The tensor-storage manipulation mirrors Megatron-LM / verl
# (``verl/utils/megatron_utils.py``): typed ``.storage()`` API plus a ``cpu_data``
# attribute attached to each flat buffer.

import os
from contextlib import nullcontext
from typing import Any, ContextManager, Iterator, List, Optional, Protocol, Tuple

import torch

from relax.utils import device as device_utils
from relax.utils.device import device_module
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


# Host-side backup tensors may use pinned memory / async copies only where the backend
# supports it — on Kunlunxin both segfault. Mirrors relax/utils/training/tensor_backper.py.
_PIN_MEMORY = device_utils.use_pinned_host_memory()
_NON_BLOCKING = device_utils.use_non_blocking_copy()


# MoE token-dispatcher cache attributes to drop before offload. Each MoE layer's
# DeepEP dispatcher / _DeepepManager stashes these on itself during the forward and
# never resets them after combine(). ``token_probs`` (torch.topk -> TopkBackward0)
# and ``dispatched_probs`` carry grad_fn, so they keep the whole MoE forward autograd
# graph — and its per-layer hidden-state activations — resident on GPU. They are
# rebuilt on the next forward, so clearing before offload is safe and reclaims that
# memory. Selective offload never touched these; TMS's whole-pool pause happened to hide
# them, which is why selective offload showed a larger residual on MoE models.
_MOE_DISPATCHER_CACHE_ATTRS = (
    "token_probs",
    "token_indices",
    "dispatched_probs",
    "dispatched_indices",
    "dispatched_routing_map",
    "dispatched_input",
    "handle",
    "tokens_per_expert",
    "routing_map",
    "probs",
    "global_local_map",
    "input_splits",
    "output_splits",
    "output_splits_tp",
    "hidden_shape",
    "hidden_shape_before_permute",
    "reversed_local_input_permutation_mapping",
    "reversed_global_input_permutation_mapping",
    "global_input_tokens_local_experts_indices",
    "local_input_tokens_global_experts_indices",
    "reversed_mapping_for_combine",
    "pad_offsets",
    "num_global_tokens_per_local_expert",
    "local_map",
    "local_probs",
)

# A MoE layer may keep several dispatcher handles: the active one, plus a saved
# training dispatcher and an inference dispatcher when it toggles modes for rollout
# (see MoELayer._saved_token_dispatcher / _inference_token_dispatcher). The real
# training-activation cache can sit on any of them, so clear all.
_MOE_DISPATCHER_ATTRS = ("token_dispatcher", "_saved_token_dispatcher", "_inference_token_dispatcher")


def torch_memory_saver_preloaded() -> bool:
    """Return True when the ``torch_memory_saver`` hook ``.so`` is
    LD_PRELOAD'ed.

    Only in that case may we touch ``torch_memory_saver`` — otherwise even
    reading ``memory_margin_bytes`` triggers ``_ensure_initialized()`` ->
    AssertionError ("invalid LD_PRELOAD"). When it is not preloaded we fall
    back to the selective offload, which needs no ``.so``.
    """
    return "torch_memory_saver" in os.environ.get("LD_PRELOAD", "")


class _OffloadStrategy(Protocol):
    """Structural interface implemented by the TMS and selective offload
    strategies.

    A ``Protocol`` (not an ABC) keeps this composition-over-inheritance: the
    two strategies don't subclass anything, they just satisfy this shape, and
    the facade holds one via delegation.
    """

    def offload(self) -> None: ...

    def reload(self) -> None: ...

    def disable_during_update(self) -> ContextManager: ...


class _TmsOffloadStrategy:
    """Offload via ``torch_memory_saver`` VMM ``pause()`` / ``resume()``."""

    def offload(self) -> None:
        from torch_memory_saver import torch_memory_saver

        torch_memory_saver.pause()

    def reload(self) -> None:
        from torch_memory_saver import torch_memory_saver

        torch_memory_saver.resume()

    def disable_during_update(self) -> ContextManager:
        # Weight update allocates temp buffers that must NOT be tracked by TMS
        # (they'd be double-counted / paused on the next sleep).
        from torch_memory_saver import torch_memory_saver

        return torch_memory_saver.disable()


class _SelectiveOffloadStrategy:
    """Selective, application-level CPU offload of the live Megatron train
    state."""

    def __init__(self, model: Optional[List], optimizer, args) -> None:
        self.model = model
        self.optimizer = optimizer
        self._actor_weights_pending_release = False
        self._standalone_cpu_weights: dict[str, torch.Tensor] = {}
        # When Megatron's --optimizer-cpu-offload is active, HybridDeviceOptimizer
        # manages its own CPU/GPU tensor placement; moving optimizer state ourselves
        # would break its invariants (_fused_adam device mismatch).
        self._skip_optimizer: bool = bool(getattr(args, "optimizer_cpu_offload", False))
        self._fsdp_cpu_params: list[torch.Tensor] = []

    def _iter_optimizers(self) -> Iterator:
        """Yield every Megatron DistributedOptimizer (unwrapping
        ChainedOptimizer)."""
        from megatron.core.optimizer import ChainedOptimizer

        opt = self.optimizer
        if isinstance(opt, ChainedOptimizer):
            yield from opt.chained_optimizers
        else:
            yield opt

    @staticmethod
    def _iter_optimizer_master_params(optimizer) -> Iterator[torch.Tensor]:
        for group in getattr(optimizer, "shard_fp32_from_float16_groups", ()) or ():
            params = group if isinstance(group, list) else (group,)
            for param in params:
                if param is not None:
                    yield param

    @staticmethod
    def _iter_adam_moments(optimizer) -> Iterator[tuple[dict, str]]:
        inner = getattr(optimizer, "optimizer", None)
        if inner is None:
            return
        for state in inner.state.values():
            for name in ("exp_avg", "exp_avg_sq"):
                if name in state:
                    yield state, name

    def _iter_ddp_buffers(self) -> Iterator:
        """Yield every DDP flat buffer (params + expert-parallel) across model
        chunks."""
        if self.model is None:
            return
        for ddp_model in self.model:
            for name in ("buffers", "expert_parallel_buffers"):
                buffers = getattr(ddp_model, name, None)
                # MegatronFSDP inherits nn.Module.buffers(), which is a method rather
                # than the flat-buffer list exposed by ordinary Megatron DDP.
                if buffers is None or callable(buffers):
                    continue
                for buffer in buffers:
                    yield buffer

    def _iter_fsdp_buffers(self) -> Iterator[Tuple[object, bool]]:
        """Yield Megatron-FSDP persistent buffers and whether their data must
        survive.

        Hybrid FSDP's helper buffers own the storage while the ordinary
        model/grad buffers are views into it, so only the owner is yielded in
        that topology.
        """
        if self.model is None:
            return
        for fsdp_model in self.model:
            param_and_grad_buffer = getattr(fsdp_model, "param_and_grad_buffer", None)
            if param_and_grad_buffer is None:
                continue
            for group in getattr(param_and_grad_buffer, "parameter_groups", []) or []:
                weight_buffers = (
                    getattr(group, "hfsdp_helper_wbuf", None) or getattr(group, "model_weight_buffer", None),
                    getattr(group, "hfsdp_helper_wtbuf", None) or getattr(group, "transpose_weight_buffer", None),
                    getattr(group, "main_weight_buffer", None),
                )
                for buffer in weight_buffers:
                    if buffer is not None:
                        yield buffer, True

                grad_buffer = getattr(group, "hfsdp_helper_gbuf", None) or getattr(group, "main_grad_buffer", None)
                if grad_buffer is not None:
                    yield grad_buffer, False

    def _iter_unique_fsdp_storages(self) -> Iterator[Tuple[object, bool]]:
        """Yield one representative for each live FSDP storage allocation.

        Megatron-FSDP packs several gradient buffers into one dtype-level
        storage. Collecting and de-duplicating before any resize prevents the
        first slice from invalidating later slices. If a storage ever mixes
        state kinds, preserving it takes precedence over discarding it.
        """
        storages = {}
        for buffer, preserve in self._iter_fsdp_buffers():
            data = getattr(buffer, "data", None)
            if not isinstance(data, torch.Tensor):
                continue
            storage = data._typed_storage()
            if storage._size() == 0:
                continue
            key = storage._cdata
            current = storages.get(key)
            if current is None or (preserve and not current[1]):
                storages[key] = (buffer, preserve)
        yield from storages.values()

    @staticmethod
    def _flat_storage_view(data: torch.Tensor, size: int) -> torch.Tensor:
        """Return a 1-D tensor spanning ``data``'s entire typed storage."""
        return data.new_empty(0).set_(data._typed_storage(), 0, (size,), (1,))

    @staticmethod
    def _param_index_map(buffer) -> dict:
        return getattr(buffer, "param_index_map", None) or getattr(buffer, "param_to_index", {})

    @torch.no_grad()
    def _clear_moe_dispatcher_caches(self) -> None:
        """Drop MoE token-dispatcher tensor caches so the pinned forward graph
        frees.

        See :data:`_MOE_DISPATCHER_CACHE_ATTRS`. No-op for non-MoE models (the
        ``token_dispatcher`` attribute is absent, so nothing is touched).
        """
        if self.model is None:
            return

        def _clear_on(obj) -> None:
            if obj is None:
                return
            for attr in _MOE_DISPATCHER_CACHE_ATTRS:
                if getattr(obj, attr, None) is not None:
                    setattr(obj, attr, None)

        for ddp_model in self.model:
            modules = ddp_model.modules() if hasattr(ddp_model, "modules") else []
            for module in modules:
                for name in _MOE_DISPATCHER_ATTRS:
                    dispatcher = getattr(module, name, None)
                    if dispatcher is None:
                        continue
                    # Cache lives on the dispatcher and on its DeepEP/HybridEP comm manager.
                    _clear_on(dispatcher)
                    _clear_on(getattr(dispatcher, "_comm_manager", None))

    def _offload_training_state(self, *, retain_parameters: bool = False) -> None:
        """Offload each buffer before the optimizer, optionally retaining GPU
        parameters for sync."""
        for buffer in self._iter_ddp_buffers():
            if not retain_parameters:
                self._copy_parameter_buffer_to_cpu(buffer, non_blocking=False)
                self._release_parameter_storage(buffer)
            if buffer.grad_data is not None and buffer.grad_data.storage().size() > 0:
                buffer.grad_data_size = buffer.grad_data.storage().size()
                buffer.grad_data.storage().resize_(0)

        # Megatron-FSDP keeps persistent weights and gradients in DataParallelBuffer.data.
        # Gradient slices may share one dtype-level storage, so operate once per storage.
        fsdp_params = []
        for model_chunk in self.model or []:
            if hasattr(model_chunk, "param_and_grad_buffer"):
                for candidate in (model_chunk, getattr(model_chunk, "module", None)):
                    normalize = getattr(candidate, "_replace_param_with_distributed_if_needed", None)
                    if callable(normalize):
                        normalize()
                        break
                fsdp_params.extend(model_chunk.parameters())
        cpu_storages = {}
        for buffer, preserve in self._iter_unique_fsdp_storages():
            data = buffer.data
            storage = data._typed_storage()
            storage_size = storage._size()
            flat_data = self._flat_storage_view(data, storage_size)
            if preserve:
                cpu_data = getattr(buffer, "_relax_cpu_data", None)
                if cpu_data is None:
                    cpu_data = torch.empty_like(flat_data, device=torch.device("cpu"), pin_memory=_PIN_MEMORY)
                    buffer._relax_cpu_data = cpu_data
                else:
                    assert cpu_data.shape == flat_data.shape, (
                        f"FSDP cpu_data shape {tuple(cpu_data.shape)} != storage shape {tuple(flat_data.shape)}"
                    )
                    assert cpu_data.dtype == flat_data.dtype, (
                        f"FSDP cpu_data dtype {cpu_data.dtype} != storage dtype {flat_data.dtype}"
                    )
                cpu_data.copy_(flat_data, non_blocking=False)
                cpu_storages[storage._cdata] = cpu_data
            buffer._relax_storage_size = storage_size
            buffer._relax_preserve_data = preserve
            storage._resize_(0)

        # Export may run while the actor sleeps with weights_backuper disabled.
        # Keep the DTensor spec, but point its local shard at the existing CPU
        # backup, including offsets for parameters sharing a flat allocation.
        if fsdp_params:
            from torch.distributed.tensor import DTensor

            for param in fsdp_params:
                local = param.to_local() if isinstance(param, DTensor) else param
                cpu_data = cpu_storages.get(local.untyped_storage()._cdata)
                if cpu_data is None:
                    continue
                cpu_view = cpu_data.as_strided(local.shape, local.stride(), local.storage_offset())
                param._relax_cpu_offload_data = (
                    DTensor(cpu_view, param._spec, requires_grad=False) if isinstance(param, DTensor) else cpu_view
                )
                self._fsdp_cpu_params.append(param)

        if not self._skip_optimizer:
            # 2. Optimizer fp32 master params (shard_fp32_from_float16_groups).
            for opt in self._iter_optimizers():
                for param in self._iter_optimizer_master_params(opt):
                    if param.device.type != "cpu":
                        param.data = param.data.to("cpu", non_blocking=False)

            # 3. Optimizer Adam state (exp_avg, exp_avg_sq) — lazily allocated, not recomputable.
            for opt in self._iter_optimizers():
                for state, name in self._iter_adam_moments(opt):
                    state[name] = state[name].to("cpu", non_blocking=False)

    def validate_optimizer_storage_aliases(self) -> str | None:
        """Check storage aliases before retaining weights and releasing
        gradients.

        Inspect only tensors moved by ordinary offload. Optimizer configuration
        and state handling remain the responsibility of the original path.
        """
        if self._skip_optimizer:
            return None

        model_storages = {
            (tensor.device, tensor.untyped_storage().data_ptr())
            for b in self._iter_ddp_buffers()
            for tensor in (b.param_data, b.grad_data)
            if tensor is not None and tensor.untyped_storage().nbytes()
        }
        for opt in self._iter_optimizers():
            tensors = list(self._iter_optimizer_master_params(opt))
            tensors.extend(state[name] for state, name in self._iter_adam_moments(opt))
            if any(
                isinstance(tensor, torch.Tensor)
                and (tensor.device, tensor.untyped_storage().data_ptr()) in model_storages
                for tensor in tensors
            ):
                return "optimizer state aliases model parameters/gradients"
        return None

    def _copy_parameter_buffer_to_cpu(self, buffer, *, non_blocking: bool) -> None:
        """Copy a DDP parameter buffer to reusable CPU storage."""
        param = buffer.param_data
        if param is None or param.storage().size() == 0:
            return
        cpu = getattr(param, "cpu_data", None)
        if cpu is None:
            cpu = torch.empty_like(param, device="cpu", pin_memory=_PIN_MEMORY)
            param.cpu_data = cpu
        if cpu.shape != param.shape or cpu.dtype != param.dtype:
            raise RuntimeError("Train-state CPU backing no longer matches the parameter buffer")
        cpu.copy_(param, non_blocking=non_blocking)
        buffer.param_data_size = param.storage().size()

    def _release_parameter_storage(self, buffer) -> None:
        """Expose the completed CPU copy, then free the DDP buffer's GPU
        storage."""
        param = buffer.param_data
        if param is None or param.storage().size() == 0:
            return
        for tensor, (start, end, *_rest) in self._param_index_map(buffer).items():
            if end - start == tensor.numel():
                tensor._relax_cpu_offload_data = param.cpu_data[start:end].view(tensor.shape)
        param.storage().resize_(0)

    @torch.no_grad()
    def offload(self) -> None:
        import gc

        if self._actor_weights_pending_release:
            raise RuntimeError("A source weight transfer still owns the training parameters")
        self._clear_moe_dispatcher_caches()
        self._offload_training_state()
        gc.collect()
        device_module.empty_cache()

    @torch.no_grad()
    def release_initial_gradients(self, weights: dict[str, torch.Tensor]) -> None:
        """Reclaim independent gradient storage before the first layout
        export."""
        buffers = list(self._iter_ddp_buffers())
        retained = {tensor.untyped_storage()._cdata for tensor in weights.values()}
        retained.update(b.param_data.untyped_storage()._cdata for b in buffers if b.param_data is not None)
        if any(b.grad_data is not None and b.grad_data.untyped_storage()._cdata in retained for b in buffers):
            return
        device_module.synchronize()
        for buffer in buffers:
            grad = buffer.grad_data
            if grad is not None and grad.storage().size():
                buffer.grad_data_size = grad.storage().size()
                grad.storage().resize_(0)
        device_module.empty_cache()

    def initial_weight_sync_supported(self, weights: dict, snapshot: dict) -> bool:
        buffers = list(self._iter_ddp_buffers())
        if self._actor_weights_pending_release or not buffers or weights.keys() != snapshot.keys():
            return False
        backing = {}
        for buffer in buffers:
            param, grad = buffer.param_data, buffer.grad_data
            cpu = getattr(param, "cpu_data", None)
            if (
                param is None
                or param.device.type != "cuda"
                or param.storage().size()
                or not getattr(buffer, "param_data_size", 0)
                or cpu is None
                or cpu.device.type != "cpu"
                or (cpu.shape, cpu.dtype) != (param.shape, param.dtype)
                or grad is not None
                and grad.storage().size()
            ):
                return False
            backing[param.untyped_storage()._cdata] = param
        if any(b.grad_data is not None and b.grad_data.untyped_storage()._cdata in backing for b in buffers):
            return False
        for name, tensor in weights.items():
            cpu = snapshot[name]
            if (
                tensor.device.type != "cuda"
                or cpu.device.type != "cpu"
                or (tensor.shape, tensor.dtype) != (cpu.shape, cpu.dtype)
            ):
                return False
            flat = backing.get(tensor.untyped_storage()._cdata)
            if flat is None:
                if not tensor.untyped_storage().nbytes():
                    return False
                continue
            view = getattr(tensor, "_relax_cpu_offload_data", None)
            if (
                view is None
                or view.untyped_storage()._cdata != flat.cpu_data.untyped_storage()._cdata
                or view.storage_offset() != tensor.storage_offset() - flat.storage_offset()
                or (view.shape, view.stride(), view.dtype) != (tensor.shape, tensor.stride(), tensor.dtype)
            ):
                return False
        return True

    def _restore_parameter_storage(self, buffer) -> None:
        buffer.param_data.storage().resize_(buffer.param_data_size)
        buffer.param_data.copy_(buffer.param_data.cpu_data, non_blocking=_NON_BLOCKING)
        for param in self._param_index_map(buffer):
            if hasattr(param, "_relax_cpu_offload_data"):
                del param._relax_cpu_offload_data

    @torch.no_grad()
    def begin_initial_weight_sync(self, weights: dict, snapshot: dict) -> torch.cuda.Event:
        """Restore only parameter storage from the committed initial backup."""
        buffers = list(self._iter_ddp_buffers())
        backing = {b.param_data.untyped_storage()._cdata for b in buffers}
        try:
            for buffer in buffers:
                self._restore_parameter_storage(buffer)
            for name, tensor in weights.items():
                if tensor.untyped_storage()._cdata not in backing:
                    tensor.copy_(snapshot[name], non_blocking=_NON_BLOCKING)
            done = torch.cuda.Event()
            done.record()
            done.synchronize()
        except BaseException:
            # No receiver has seen a source handle at this point.
            device_module.synchronize()
            for buffer in buffers:
                self._release_parameter_storage(buffer)
            raise
        self._cpu_backup_done = done
        self._cpu_weight_snapshot = snapshot
        self._actor_weights_pending_release = True
        return done

    @torch.no_grad()
    def begin_weight_sync(self, weights: dict[str, torch.Tensor], *, overlap: bool) -> torch.cuda.Event:
        """Back up Actor weights to CPU while keeping their GPU storage
        readable.

        The caller must first wait for optimizer and parameter-gather writes.
        This method releases gradients and offloads optimizer state, but does
        not send weights. With overlap=False it waits for the CPU backup before
        returning. In both modes, keep GPU weights unchanged until the caller
        receives every receiver ACK and calls finish_weight_sync.
        """
        if self._actor_weights_pending_release:
            raise RuntimeError("A source weight transfer is already pending")
        buffers = list(self._iter_ddp_buffers())
        # A fully frozen pipeline stage backs up its standalone weights below.
        if any(b.param_data is None or b.param_data.storage().size() == 0 for b in buffers):
            raise RuntimeError("Source weight sync requires resident DDP parameter allocations")
        by_storage = {b.param_data.untyped_storage().data_ptr(): b.param_data for b in buffers}
        gradient_storages = {
            b.grad_data.untyped_storage().data_ptr()
            for b in buffers
            if b.grad_data is not None and b.grad_data.untyped_storage().nbytes()
        }
        if not gradient_storages.isdisjoint(by_storage) or not gradient_storages.isdisjoint(
            tensor.untyped_storage().data_ptr() for tensor in weights.values()
        ):
            raise RuntimeError("Source weight sync cannot release gradients that alias retained parameters or buffers")
        host_qwen_ple_names = {
            name
            for name, tensor in weights.items()
            if name.endswith(".per_layer_embedding.ple_embedding.ngram_embedding.weight")
            and tensor.device.type == "cpu"
            and not tensor.requires_grad
        }
        if any(t.device.type != "cuda" and name not in host_qwen_ple_names for name, t in weights.items()):
            raise RuntimeError("Source weight sync requires CUDA weights except frozen host PLE tables")
        reason = self.validate_optimizer_storage_aliases()
        if reason is not None:
            raise RuntimeError(f"Optimizer state can no longer be offloaded safely: {reason}")
        self._clear_moe_dispatcher_caches()
        # TODO(agent): overlap optimizer-state D2H with weight sync once pinned
        # buffers, completion events, storage aliases and memory headroom are
        # qualified. For now finish its blocking offload before sending weights.
        self._offload_training_state(retain_parameters=True)
        device_module.empty_cache()
        self._actor_weights_pending_release = True
        self._cpu_backup_stream = torch.cuda.Stream()
        self._cpu_backup_stream.wait_stream(torch.cuda.current_stream())
        snapshot = {}
        with torch.cuda.stream(self._cpu_backup_stream):
            for buffer in buffers:
                self._copy_parameter_buffer_to_cpu(buffer, non_blocking=True)
            for name, tensor in weights.items():
                if name in host_qwen_ple_names:
                    # The immutable host table already is its own CPU backup.
                    snapshot[name] = tensor.detach()
                    continue
                flat = by_storage.get(tensor.untyped_storage().data_ptr())
                if flat is not None:
                    if tensor.dtype != flat.dtype:
                        raise RuntimeError("A parameter has a different dtype from its backing allocation")
                    offset = tensor.storage_offset() - flat.storage_offset()
                    snapshot[name] = flat.cpu_data.as_strided(tensor.shape, tensor.stride(), offset)
                else:
                    cpu = self._standalone_cpu_weights.get(name)
                    if cpu is None:
                        cpu = torch.empty_like(tensor, device="cpu", pin_memory=True)
                        self._standalone_cpu_weights[name] = cpu
                    if cpu.shape != tensor.shape or cpu.dtype != tensor.dtype:
                        raise RuntimeError("Standalone parameter layout changed during source weight sync")
                    cpu.copy_(tensor.detach(), non_blocking=True)
                    snapshot[name] = cpu
            self._cpu_backup_done = torch.cuda.Event()
            self._cpu_backup_done.record()
        self._cpu_weight_snapshot = snapshot
        if not overlap:
            self._cpu_backup_done.synchronize()
        return self._cpu_backup_done

    @torch.no_grad()
    def finish_weight_sync(self) -> dict[str, torch.Tensor]:
        """Wait for CPU backup, free GPU parameter storage, and return CPU
        views.

        The caller must already have all receiver ACKs, including completion of
        CUDA reads and closure of IPC mappings. This method does not wait for
        receivers itself.
        """
        if not self._actor_weights_pending_release:
            raise RuntimeError("No source weight transfer is pending")
        self._cpu_backup_done.synchronize()
        for buffer in self._iter_ddp_buffers():
            self._release_parameter_storage(buffer)
        self._actor_weights_pending_release = False
        snapshot, self._cpu_weight_snapshot = self._cpu_weight_snapshot, None
        device_module.empty_cache()
        return snapshot

    @torch.no_grad()
    def reload(self) -> None:
        import gc

        if self._actor_weights_pending_release:
            raise RuntimeError("Cannot reload while a source weight transfer is pending")
        device = device_utils.make_current_torch_device()
        # 1. Model DDP flat buffers.
        for buffer in self._iter_ddp_buffers():
            # grad_data: reallocate and zero (contents were discarded on offload).
            if (
                buffer.grad_data is not None
                and hasattr(buffer, "grad_data_size")
                and buffer.grad_data.storage().size() == 0
            ):
                buffer.grad_data.storage().resize_(buffer.grad_data_size)
                buffer.grad_data.zero_()
                del buffer.grad_data_size
            # param_data: reallocate and copy back from the CPU backup.
            if (
                buffer.param_data is not None
                and hasattr(buffer, "param_data_size")
                and buffer.param_data.storage().size() == 0
            ):
                self._restore_parameter_storage(buffer)
                # param_data_size and the pinned cpu_data deliberately outlive this call:
                # the next offload() reuses the same host buffer (see offload()).

        # Restore each FSDP storage through the representative selected by offload().
        # A flat storage view is required for packed gradient buffers: zeroing only the
        # representative group's slice would leave the other groups uninitialized.
        for buffer, _preserve in self._iter_fsdp_buffers():
            if not hasattr(buffer, "_relax_storage_size"):
                continue
            data = buffer.data
            storage = data._typed_storage()
            if storage._size() == 0:
                storage._resize_(buffer._relax_storage_size)
                flat_data = self._flat_storage_view(data, buffer._relax_storage_size)
                if buffer._relax_preserve_data:
                    flat_data.copy_(buffer._relax_cpu_data, non_blocking=_NON_BLOCKING)
                else:
                    flat_data.zero_()
                del buffer._relax_storage_size
                del buffer._relax_preserve_data
        for param in self._fsdp_cpu_params:
            del param._relax_cpu_offload_data
        self._fsdp_cpu_params.clear()
        if _NON_BLOCKING:
            # The H2D copies above are async; make them observable to non-stream code
            # (and to the optimizer-state moves below) before returning.
            device_module.synchronize()

        if not self._skip_optimizer:
            # 2. Optimizer fp32 master params.
            for opt in self._iter_optimizers():
                for param in self._iter_optimizer_master_params(opt):
                    if param.device.type == "cpu":
                        param.data = param.data.to(device, non_blocking=False)

            # 3. Optimizer Adam state.
            for opt in self._iter_optimizers():
                for state, name in self._iter_adam_moments(opt):
                    state[name] = state[name].to(device, non_blocking=False)

        gc.collect()
        device_module.empty_cache()

    def disable_during_update(self) -> ContextManager:
        # Selective offload doesn't hook the allocator, so nothing to disable.
        #
        # This is also deliberately NOT the place to toggle expandable_segments. Enabling
        # it is supported on this path (no torch_memory_saver clash) and does help
        # offload()'s resize_(0) + empty_cache() hand whole segments back to the driver,
        # but it belongs to the user via --train-env-vars, not as a hidden side effect of
        # --selective-offload. The IPC bucket allocator separately scopes ordinary
        # allocation to transport buffers, restoring the training configuration before
        # conversion and communication continue.
        return nullcontext()


class MegatronTrainStateOffloader:
    """Facade over the TMS and selective offload strategies for colocate
    sleep/wake.

    Strategy selection:
      * Default: ``torch_memory_saver`` (when its hook ``.so`` is LD_PRELOAD'ed and
        the allocator supports it).
      * ``--selective-offload``: force the application-level selective offload,
        regardless of TMS availability.
      * Safety fallback: if TMS is requested (default) but not preloaded/usable,
        fall back to the selective path with a warning.

    When ``offload_train`` is disabled :attr:`enabled` is ``False`` and every method
    is a no-op.
    """

    def __init__(self, model: Optional[List], optimizer, args) -> None:
        self.enabled: bool = bool(args.offload_train)
        self.uses_tms: bool = False

        # Default is torch_memory_saver; --selective-offload forces the selective path.
        force_selective = bool(args.selective_offload)
        if self.enabled and not force_selective:
            if torch_memory_saver_preloaded():
                self.uses_tms = self._init_torch_memory_saver(args)
            else:
                logger.warning(
                    "torch_memory_saver hook is not LD_PRELOAD'ed; falling back to selective "
                    "offload. Pass --selective-offload to select it explicitly and silence this warning."
                )

        if self.enabled and not self.uses_tms and getattr(args, "optimizer", "adam") == "sgd":
            raise ValueError(
                "SGD does not support selective train-state offload; use a working "
                "torch_memory_saver configuration or disable train-state offload."
            )

        self._strategy: _OffloadStrategy = (
            _TmsOffloadStrategy() if self.uses_tms else _SelectiveOffloadStrategy(model, optimizer, args)
        )

        if self.enabled:
            logger.info("Train-state offload enabled (strategy=%s)", "tms" if self.uses_tms else "selective")

    @staticmethod
    def _init_torch_memory_saver(args) -> bool:
        """Configure torch_memory_saver; return True iff it is usable for
        offload."""
        from torch_memory_saver import torch_memory_saver

        margin = max(int(getattr(args, "train_memory_margin_bytes", 0)), 0)
        try:
            torch_memory_saver.memory_margin_bytes = margin
            if margin > 0:
                logger.info(f"Set torch_memory_saver.memory_margin_bytes to {margin}")
            return True
        except (RuntimeError, NotImplementedError, AssertionError) as e:
            logger.warning(
                f"torch_memory_saver is unavailable in the current allocator mode ({e}); "
                "falling back to selective offload."
            )
            return False

    def offload(self) -> None:
        """Offload the train state off the device (sleep).

        No-op when disabled.
        """
        if self.enabled:
            self._strategy.offload()

    def reload(self) -> None:
        """Reload the train state back onto the device (wake_up).

        No-op when disabled.
        """
        if self.enabled:
            self._strategy.reload()

    def begin_weight_sync(self, weights: dict[str, torch.Tensor], *, overlap: bool) -> torch.cuda.Event:
        """Prepare the CPU backup and retain Actor GPU weights for the
        sender."""
        if not self.enabled or self.uses_tms:
            raise RuntimeError("Source weight sync requires selective train-state offload")
        return self._strategy.begin_weight_sync(weights, overlap=overlap)

    def validate_actor_weight_retention(self) -> str | None:
        """Check selective offload, CUDA and optimizer support without changing
        state."""
        if not self.enabled or self.uses_tms:
            return "requires selective train-state offload"
        if not torch.cuda.is_available() or torch.version.hip is not None:
            return "source weight transfer requires CUDA"
        return self._strategy.validate_optimizer_storage_aliases()

    def release_initial_gradients(self, weights: dict[str, torch.Tensor]) -> None:
        if self.enabled and not self.uses_tms:
            self._strategy.release_initial_gradients(weights)

    def initial_weight_sync_supported(self, weights: dict, snapshot: dict) -> bool:
        return self.enabled and not self.uses_tms and self._strategy.initial_weight_sync_supported(weights, snapshot)

    def begin_initial_weight_sync(self, weights: dict, snapshot: dict) -> torch.cuda.Event:
        return self._strategy.begin_initial_weight_sync(weights, snapshot)

    def abort_initial_weight_sync(self) -> None:
        if self._strategy._actor_weights_pending_release:
            self.finish_weight_sync()

    def finish_weight_sync(self) -> dict[str, torch.Tensor]:
        """Release Actor GPU weights after receiver ACKs; return the CPU
        backup."""
        if not self.enabled or self.uses_tms:
            raise RuntimeError("Source weight sync requires selective train-state offload")
        return self._strategy.finish_weight_sync()

    def disable_during_update(self) -> ContextManager:
        """Context manager wrapping weight update so offload bookkeeping stays
        consistent."""
        if not self.enabled:
            return nullcontext()
        return self._strategy.disable_during_update()


def configure_train_process_group_retention(args: Any, offloader: Any, group: Any) -> bool:
    """Agree once across Actor ranks before keeping their NCCL resources.

    Selective offload moves model/optimizer storage explicitly. TMS pauses its
    whole allocation pool, so retaining training communicators through that
    pause is not supported by this policy.
    """
    import torch.distributed as dist

    requested = args.keep_train_process_groups
    reason = None
    if requested:
        if not args.colocate or not args.offload_train:
            reason = "requires colocate and train-state offload"
        elif getattr(args, "fully_async", False) or getattr(args, "hybrid", False):
            reason = "requires the synchronous Actor lifecycle"
        elif getattr(args, "moe_megakernel_backend", None) == "mok":
            reason = "MoK is unsupported with --keep-train-process-groups"
        elif offloader.uses_tms:
            reason = "requires --selective-offload; retaining training communicators across TMS pause is unsupported"
    records = [None] * dist.get_world_size(group)
    dist.all_gather_object(records, (requested, reason), group=group)
    if any(record[0] != requested for record in records):
        raise ValueError("Actor ranks disagree on --keep-train-process-groups")
    reasons = sorted({record[1] for record in records if record[1] is not None})
    if reasons:
        raise ValueError("Cannot retain training process groups: " + "; ".join(reasons))
    if requested and dist.get_rank(group) == 0:
        logger.info("Keeping training process groups across per-step offload; NCCL allocations remain resident")
    return requested
