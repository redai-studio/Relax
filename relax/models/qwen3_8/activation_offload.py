# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Experimental decoder activation offload using Transformer Engine 2.18.

Scope ``all_non_moe`` transfers eligible saves from QSA, GDN and PLE layers,
keeping only native MoE checkpoints. The default ``qsa`` policy is unchanged.
Neither policy transfers the resident tail layers, MTP or heads. Small and
noncontiguous saves may remain resident under TE's eligibility rules.

By default the last two decoder layers stay resident to give TE a copy/compute
overlap window. More resident layers delay forward release and prefetch earlier,
trading GPU memory for overlap through TE's native scheduler.

In the default qsa policy, GDN layers use whole-layer MCore checkpoints, except
layers containing PLE, which retain selective GDN/MoE checkpoints. QSA layers checkpoint MoE; MTP
and heads remain resident. QSA layers split their pre-MoE saves from layer-tail
saves: TE's manual controller starts the prefix at MoE entry, while the native
layer scheduler handles the tail. MoE checkpoint inputs stay resident. Both
controllers share one transfer stream and the configured resident-layer window.
Only sequential PP=1 training is supported, with each microbatch's backward
completed before the next forward.
"""

from functools import wraps
from importlib.metadata import version
from typing import Any, Callable

import torch

from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


def configure_provider(args: Any, provider: Any) -> None:
    """Select native GDN/MoE replay before modules derive recompute flags."""
    if not Envs.RELAX_QWEN38_ACTIVATION_OFFLOAD:
        return
    if getattr(args, "loss_type", None) != "sft":
        raise ValueError("Qwen3.8 activation offload currently supports SFT actors only")
    if not (getattr(provider, "qsa_indexer_n_heads", None) and getattr(provider, "ple_layer_ids", None)):
        raise ValueError("Qwen3.8 activation offload requires a Qwen3.8 Bridge provider")
    for field in ("tensor_model_parallel_size", "pipeline_model_parallel_size", "expert_tensor_parallel_size"):
        if getattr(provider, field, 1) != 1:
            raise ValueError(f"Qwen3.8 activation offload requires {field}=1")
    if not getattr(provider, "bf16", False) or getattr(provider, "fp8", None) or getattr(provider, "fp4", None):
        raise ValueError("Qwen3.8 activation offload currently requires BF16 without FP8/FP4")
    for field in (
        "cpu_offloading",
        "fine_grained_activation_offloading",
        "distribute_saved_activations",
        "virtual_pipeline_model_parallel_size",
        "use_rollout_indexer_replay",
        "enable_cuda_graph",
        "external_cuda_graph",
    ):
        if getattr(args, field, None) or getattr(provider, field, None):
            raise ValueError(f"Qwen3.8 activation offload cannot be combined with {field}")
    if any(getattr(config, "cuda_graph_impl", "none") not in (None, "none") for config in (args, provider)):
        raise ValueError("Qwen3.8 activation offload does not support CUDA graphs")
    if Envs.RELAX_QWEN38_RETAIN_QSA_ATTENTION:
        raise ValueError("Qwen3.8 activation offload replaces QSA attention retention")
    if Envs.RELAX_QWEN38_PLE_STREAMED:
        raise ValueError("Qwen3.8 activation offload cannot be combined with PLE stream checkpointing")
    if getattr(provider, "qsa_indexer_loss_coeff", 0) != 0:
        raise ValueError("Qwen3.8 activation offload requires a frozen Stage-1 QSA indexer")
    if getattr(provider, "linear_cp_mode", None) == "all_gather":
        raise ValueError("Qwen3.8 activation offload requires native GDN context parallelism")
    scope = Envs.RELAX_QWEN38_ACTIVATION_OFFLOAD_SCOPE
    if scope not in ("qsa", "all_non_moe"):
        raise ValueError("Activation offload scope must be qsa or all_non_moe")
    provider.recompute_granularity = "selective"
    provider.recompute_modules = ["moe"] if scope == "all_non_moe" else ["moe", "gdn"]
    provider.recompute_method = None
    provider.recompute_num_layers = None
    logger.info("Qwen3.8 activation offload scope=%s, recompute_modules=%s", scope, provider.recompute_modules)


def _is_parameter_storage(tensor: torch.Tensor, layer: torch.nn.Module) -> bool:
    """Recognize parameter views after FSDP has published their current
    storage.

    Do not cache pointers at installation or layer entry: a child module's FSDP
    pre-hook can republish parameters immediately before the save.
    """
    storage = tensor.untyped_storage().data_ptr()
    return any(
        parameter.device == tensor.device and parameter.untyped_storage().data_ptr() == storage
        for parameter in layer.parameters()
    )


def _checkpoint_layer(native_forward: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    """Checkpoint inside the existing FSDP unit without changing module
    names."""
    inputs = (*args, *kwargs.values())
    if not any(isinstance(value, torch.Tensor) and value.requires_grad for value in inputs):
        # A frozen embedding can leave the first layer without a differentiable
        # input. Reentrant checkpointing would also drop its parameter gradients.
        return native_forward(*args, **kwargs)
    from megatron.core.tensor_parallel import checkpoint

    positional_count = len(args)
    keys = tuple(kwargs)

    def replay(*inputs: Any) -> Any:
        return native_forward(*inputs[:positional_count], **dict(zip(keys, inputs[positional_count:])))

    # Include keyword tensors, especially hidden_states, in autograd's inputs.
    # The replay closure retains no original tensor arguments.
    return checkpoint(replay, False, *inputs)


def _trace_transfer(method: Callable[..., Any], index: int, operation: str) -> Callable[..., Any]:
    """Label CPU enqueue/wait calls; CUDA correlation identifies actual
    copies."""

    @wraps(method)
    def traced(*args: Any, **kwargs: Any) -> Any:
        with torch.profiler.record_function(f"[Offload]L{index + 1}/{operation}"):
            return method(*args, **kwargs)

    return traced


class _MetadataFirstOffload:
    """Defer TE bulk copies until the next MoE metadata event is recorded.

    This only changes forward enqueue order. TE still owns tensor references,
    completion events, release deadlines and backward reload. An earlier bulk
    copy already in flight cannot be preempted by this gate.
    """

    def __init__(self, synchronizer: Any, dispatchers: list[tuple[int, Any]]) -> None:
        self.pending: dict[int, Callable[[], None]] = {}
        self.stream = synchronizer.offload_stream
        for index, state in synchronizer.layer_states.items():
            self._wrap_state(index, state)
        for index, dispatcher in dispatchers:
            self._wrap_dispatcher(index, dispatcher)

    def _wrap_state(self, index: int, state: Any) -> None:
        start = state.start_offload
        release = state.release_activation_forward_gpu_memory

        def defer() -> None:
            if not state.fwd_gpu_tensor_group.tensor_list:
                start()
                return
            if index in self.pending:
                raise RuntimeError("Activation offload was queued twice before metadata completion")
            # Keep TE's original GPU tensor group alive until start() runs.
            self.pending[index] = start

        def release_after_start() -> None:
            # Some paths may skip metadata (e.g. no transfer on this layer).
            # Never let TE release an unstarted copy or postpone its deadline.
            pending = self.pending.pop(index, None)
            if pending is not None:
                with torch.profiler.record_function(f"[Offload]L{index + 1}/metadata_gate_fallback"):
                    pending()
            release()

        state.start_offload = defer
        state.release_activation_forward_gpu_memory = release_after_start

    def _wrap_dispatcher(self, index: int, dispatcher: Any) -> None:
        native = dispatcher._maybe_dtoh_and_synchronize

        @wraps(native)
        def metadata_ready(point: str, *args: Any, **kwargs: Any) -> Any:
            with torch.profiler.record_function(f"[MoEMetadata]L{index + 1}/{point}"):
                result = native(point, *args, **kwargs)
                if point == dispatcher.cuda_dtoh_point and self.pending:
                    # Record/order metadata BEFORE starting bulk copies. Do not
                    # replace the dispatcher's CPU wait, which protects CPU reads.
                    event = getattr(dispatcher, "d2h_event", None)
                    if event is None:
                        raise RuntimeError("MoE dispatcher did not record its metadata completion event")
                    self.stream.wait_event(event)
                    for layer in list(self.pending):
                        with torch.profiler.record_function(f"[Offload]L{layer + 1}/after_moe_metadata"):
                            self.pending.pop(layer)()
                return result

        dispatcher._maybe_dtoh_and_synchronize = metadata_ready


class _DecoderOffload:
    """Adapt TE's saved tensor hooks without transferring FSDP weight views."""

    def __init__(
        self,
        layers: list[torch.nn.Module],
        offload_layers: set[int] | None = None,
        checkpoint_layers: set[int] | None = None,
        metadata_dispatchers: list[tuple[int, Any]] | None = None,
        early_offload_modules: dict[int, torch.nn.Module] | None = None,
    ) -> None:
        resident_layers = Envs.RELAX_QWEN38_ACTIVATION_OFFLOAD_RESIDENT_LAYERS
        if not 2 <= resident_layers < len(layers):
            raise ValueError("Activation offload requires 2 <= resident layers < decoder layers")
        from transformer_engine.pytorch import cpu_offload

        if version("transformer-engine").split(".")[:2] != ["2", "18"] or cpu_offload.NVTE_CPU_OFFLOAD_V1:
            raise RuntimeError(
                "Qwen3.8 activation offload requires Transformer Engine 2.18 with NVTE_CPU_OFFLOAD_V1=0"
            )
        self.context, self.commit = cpu_offload.get_cpu_offload_context(
            enabled=True, num_layers=len(layers) - resident_layers, model_layers=len(layers), offload_weights=False
        )
        # TE 2.18 exposes this on its context. Keep the version guard above:
        # this adapter relies on the synchronizer's push/pop implementation.
        self.synchronizer = self.context.offload_synchronizer
        self.offload_layers = frozenset(range(len(layers)) if offload_layers is None else offload_layers)
        self.checkpoint_layers = frozenset(checkpoint_layers or ())
        if self.checkpoint_layers & self.offload_layers:
            raise ValueError("Whole-layer checkpoints and offload must select disjoint layers")
        if Envs.RELAX_QWEN38_ACTIVATION_OFFLOAD_TRACE:
            for index, state in self.synchronizer.layer_states.items():
                for method in ("start_offload", "release_activation_forward_gpu_memory", "start_reload", "pop_tensor"):
                    setattr(state, method, _trace_transfer(getattr(state, method), index, method))
        self.metadata_gate = (
            _MetadataFirstOffload(self.synchronizer, metadata_dispatchers) if metadata_dispatchers else None
        )
        self.resident_layers = resident_layers
        self.prefix = cpu_offload.ManualOffloadSynchronizer(
            len(layers), offload_stream=self.synchronizer.offload_stream
        )
        self.prefix_layers = {
            index
            for index in (early_offload_modules or {})
            if index in self.offload_layers
            and index < len(layers) - resident_layers
            and index not in self.checkpoint_layers
        }
        self.collect_prefix = False
        if Envs.RELAX_QWEN38_ACTIVATION_OFFLOAD_TRACE:
            for index in self.prefix_layers:
                state = self.prefix.layer_states[index]
                for method in ("start_offload", "release_activation_forward_gpu_memory", "start_reload", "pop_tensor"):
                    setattr(state, method, _trace_transfer(getattr(state, method), index, f"prefix/{method}"))
        self.prefix_metadata_gate = (
            _MetadataFirstOffload(self.prefix, metadata_dispatchers)
            if self.prefix_layers and metadata_dispatchers
            else None
        )
        for index in self.prefix_layers:
            self._wrap_moe(early_offload_modules[index], index)
        self.next_layer = 0
        self.pending_backward = False
        for index, layer in enumerate(layers):
            layer.forward = self._wrap(layer, index, len(layers))

    def _finish_backward(self) -> None:
        for index in self.prefix_layers:
            self.prefix.layer_states[index].release_all_memory()
        self.pending_backward = False
        self.next_layer = 0

    def _wrap_moe(self, moe: torch.nn.Module, index: int) -> None:
        native = moe.forward

        @wraps(native)
        def forward(*args: Any, **kwargs: Any) -> Any:
            if self.pending_backward or not moe.training or not self.collect_prefix:
                return native(*args, **kwargs)
            self.collect_prefix = False
            # Seal the pre-MoE saves before starting transfers; subsequent saves
            # go into the existing layer-tail group, never an in-flight group.
            self.prefix.layer_states[index].start_offload()
            # Native MoE checkpoint inputs must stay resident so replay itself
            # can overlap attention H2D. Its inner activations remain recomputed.
            with torch.autograd.graph.saved_tensors_hooks(lambda tensor: tensor, lambda tensor: tensor):
                return native(*args, **kwargs)

        moe.forward = forward

    def _prefix_backward(self, index: int) -> None:
        # As in TE's default scheduler, the previous sequential layer has
        # completed its backward before the next layer's prehook executes.
        if index + 1 in self.prefix_layers:
            self.prefix.layer_states[index + 1].release_all_memory()
        target = index - self.resident_layers + 1
        if target in self.prefix_layers:
            self.prefix.layer_states[target].start_reload()

    def _wrap(self, layer: torch.nn.Module, index: int, count: int) -> Callable[..., Any]:
        native_forward = layer.forward

        def pack(tensor: torch.Tensor) -> Any:
            if index not in self.offload_layers or _is_parameter_storage(tensor, layer):
                # Parameter storage remains under the distributed wrapper's
                # ownership; the transfer engine must not copy these views.
                return ("resident", tensor)
            if self.collect_prefix and index in self.prefix_layers:
                return ("prefix", self.prefix.layer_states[index].push_tensor(tensor))
            return ("tail", self.synchronizer.push_tensor(tensor))

        def unpack(saved: Any) -> torch.Tensor:
            group, value = saved
            if group == "resident":
                return value
            if group == "prefix":
                return self.prefix.layer_states[index].pop_tensor(value)
            return self.synchronizer.pop_tensor(value)

        @wraps(native_forward)
        def forward(*args: Any, **kwargs: Any) -> Any:
            if not torch.is_grad_enabled() or not layer.training:
                return native_forward(*args, **kwargs)
            if self.pending_backward or index != self.next_layer:
                raise RuntimeError(
                    "Activation offload requires ordered layers and a completed backward per microbatch"
                )
            release = index - self.resident_layers
            if release in self.prefix_layers:
                self.prefix.layer_states[release].release_activation_forward_gpu_memory()
            self.collect_prefix = index in self.prefix_layers
            if index in self.checkpoint_layers:
                # Advance an empty TE group, then save the layer input on GPU.
                # The original FSDP output hook gathers weights before replay;
                # its input hook releases them after checkpoint backward.
                with self.context:
                    pass
                result = _checkpoint_layer(native_forward, args, kwargs)
            else:
                with self.context, torch.autograd.graph.saved_tensors_hooks(pack, unpack):
                    result = native_forward(*args, **kwargs)
            if self.collect_prefix:
                # Conditional layers may skip MoE entirely. Still finish their
                # saves and honor the same release/reload lifecycle.
                self.collect_prefix = False
                self.prefix.layer_states[index].start_offload()
            hidden = result[0] if isinstance(result, tuple) else result
            self.commit(hidden)
            if self.prefix_layers:
                hidden.grad_fn.register_prehook(lambda *unused: self._prefix_backward(index))
            self.next_layer += 1
            if index == count - 1:
                self.pending_backward = True

                def begin_backward(*_: Any) -> None:
                    torch.autograd.Variable._execution_engine.queue_callback(self._finish_backward)

                hidden.grad_fn.register_prehook(begin_backward)
            return result

        return forward


def install(chunks: list[torch.nn.Module]) -> None:
    """Install after FSDP wrapping; preserve all module forward/backward
    hooks."""
    if not Envs.RELAX_QWEN38_ACTIVATION_OFFLOAD:
        return
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.transformer_block import Qwen3VLTransformerBlock
    from megatron.core.models.hybrid.hybrid_block import HybridStack
    from megatron.core.ssm.gated_delta_net import GatedDeltaNet
    from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear
    from megatron.core.transformer.experimental_attention_variant.qsa import QwenSparseSelfAttention
    from megatron.core.transformer.moe.moe_layer import MoELayer
    from megatron.core.transformer.transformer_block import TransformerBlock

    if len(chunks) != 1:
        raise ValueError("Qwen3.8 activation offload requires a single model chunk")
    stacks = [
        module
        for module in chunks[0].modules()
        if isinstance(module, (HybridStack, Qwen3VLTransformerBlock, TransformerBlock))
        and not getattr(module, "is_mtp_layer", False)
        and any(isinstance(child, MoELayer) for child in module.modules())
    ]
    if len(stacks) != 1 or hasattr(stacks[0], "_relax_activation_offload"):
        raise ValueError("Qwen3.8 activation offload requires one unwrapped decoder stack")
    stack = stacks[0]
    scope = Envs.RELAX_QWEN38_ACTIVATION_OFFLOAD_SCOPE
    if scope not in ("qsa", "all_non_moe"):
        raise ValueError("Activation offload scope must be qsa or all_non_moe")
    expected_recompute = ["moe"] if scope == "all_non_moe" else ["moe", "gdn"]
    if stack.config.recompute_granularity != "selective" or stack.config.recompute_modules != expected_recompute:
        raise ValueError("Activation offload must configure the Bridge provider before model construction")
    layers = list(stack.layers)
    resident_layers = Envs.RELAX_QWEN38_ACTIVATION_OFFLOAD_RESIDENT_LAYERS
    if not 2 <= resident_layers < len(layers):
        raise ValueError("Activation offload requires 2 <= resident layers < decoder layers")
    offload_layers = {
        index for index, layer in enumerate(layers) if isinstance(layer.self_attention, QwenSparseSelfAttention)
    }
    if scope == "all_non_moe":
        offload_layers = set(range(len(layers)))
    if not any(index < len(layers) - resident_layers for index in offload_layers):
        raise ValueError("Activation offload requires an eligible layer before the resident tail")
    for index, layer in enumerate(layers):
        if index not in offload_layers and not (
            isinstance(layer.self_attention, GatedDeltaNet) and layer.self_attention.recompute_gdn
        ):
            raise ValueError("Activation offload requires native GDN recomputation in non-QSA layers")
    metadata_dispatchers = []
    early_offload_modules = {}
    for layer_index, layer in enumerate(layers):
        moes = [module for module in layer.modules() if isinstance(module, MoELayer)]
        if not moes or any(not module.moe_layer_recompute for module in moes):
            raise ValueError("Activation offload requires native MoE recomputation in every decoder layer")
        if isinstance(layer.self_attention, QwenSparseSelfAttention) and len(moes) == 1:
            early_offload_modules[layer_index] = moes[0]
        for moe in moes:
            dispatcher = getattr(moe, "token_dispatcher", None)
            if (
                type(dispatcher).__name__ == "MoEAlltoAllTokenDispatcher"
                and getattr(dispatcher, "drop_and_pad", True) is False
                and callable(getattr(dispatcher, "_maybe_dtoh_and_synchronize", None))
                and getattr(dispatcher, "cuda_dtoh_point", None) is not None
            ):
                metadata_dispatchers.append((layer_index, dispatcher))
        moe_modules = {child for moe in moes for child in moe.modules()}
        for module in layer.modules():
            if (
                module not in moe_modules
                and isinstance(module, (ColumnParallelLinear, RowParallelLinear))
                and module.gradient_accumulation_fusion
            ):
                # Saved-tensor hooks unwrap Parameter Python attributes even
                # on passthrough. TE retains an original-weight reference;
                # native fused wgrad instead reads main_grad from the save.
                raise ValueError("Activation offload requires TE linears for fused wgrad outside MoE checkpoints")
            if type(module).__name__ == "QwenSparseSelfAttention" and any(
                parameter.requires_grad for parameter in module.indexer.parameters()
            ):
                raise ValueError("Activation offload requires frozen QSA indexer parameters")
    checkpoint_layers = {
        index
        for index, layer in enumerate(layers)
        if scope == "qsa" and index not in offload_layers and getattr(layer, "per_layer_embedding", None) is None
    }
    for index in checkpoint_layers:
        layers[index].self_attention.recompute_gdn = False
        for module in layers[index].modules():
            if isinstance(module, MoELayer):
                module.moe_layer_recompute = False
    # Only use the gate when every decoder layer exposes the known native
    # metadata protocol. Other dispatchers retain the existing TE schedule.
    if {index for index, _ in metadata_dispatchers} != set(range(len(layers))):
        metadata_dispatchers = []
        logger.warning("MoE metadata-first offload unavailable for this dispatcher; retaining native TE scheduling")
    stack._relax_activation_offload = _DecoderOffload(
        layers, offload_layers, checkpoint_layers, metadata_dispatchers, early_offload_modules
    )
    logger.info(
        "QSA pre-MoE activation groups enabled for layers %s",
        sorted(index + 1 for index in stack._relax_activation_offload.prefix_layers),
    )
    if metadata_dispatchers:
        logger.info("Activation D2H deferred until the following MoE metadata completion event")
    if scope == "all_non_moe":
        logger.info(
            "Qwen3.8 all_non_moe offload: first %d decoder layers eligible; native MoE recomputation retained. "
            "Last %d layers, MTP and heads remain resident; small/noncontiguous saves may remain on GPU.",
            len(layers) - resident_layers,
            resident_layers,
        )
        return
    logger.info(
        "Qwen3.8 activation offload enabled for %d/%d QSA layers; %d GDN layers use whole-layer checkpoints. "
        "PLE layers retain selective checkpoints. Last %d layers, MTP and heads have no transfers. "
        "TE retains small/noncontiguous saves; parameter storage stays under FSDP ownership.",
        sum(index < len(layers) - resident_layers for index in offload_layers),
        len(offload_layers),
        len(checkpoint_layers),
        resident_layers,
    )
