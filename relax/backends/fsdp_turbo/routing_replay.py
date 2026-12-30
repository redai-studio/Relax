# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Rollout routing replay for the fsdp_turbo backend.

SGLang records the MoE top-k expert ids chosen during rollout.  This module
makes the FSDPTurbo training forward reuse those ids instead of re-running
``torch.topk`` on a (possibly slightly different) FP32 router, which removes
one source of train/rollout mismatch in GRPO.

Only ``--use-rollout-routing-replay`` is implemented here.  The Megatron-only
train-side record/replay variant (``--use-routing-replay``) is rejected by
``validate_fsdp_turbo_args``.

Layout contract
---------------
``Sample.rollout_routed_experts`` is ``[seq_len - 1, num_layers, topk]``
(produced by ``relax/engine/rollout/sglang_rollout.py``).  The training
forward sees ``seq_len`` tokens: the last token has no next-token label, so
every sample is padded by one row before the replay stream is handed to the
routers.  Padded/packed batches then follow the same layout as
``model_utils._pad_batch`` / ``packed_rl.packed_response_log_probs``.
"""

from __future__ import annotations

import os
import re
from types import MethodType
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from .packed_sft import DocumentLayout

logger = get_logger(__name__)

_ROUTER_LAYER_PATTERN = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


def _parse_layer_idx(name: str) -> int | None:
    """Return the decoder layer index encoded in a router module name."""
    match = _ROUTER_LAYER_PATTERN.search(name)
    return int(match.group(1)) if match else None


def _is_mtp_name(name: str) -> bool:
    """MTP routers are trained but never run by the rollout engine."""
    return "mtp" in name.split(".")


def _global_rank() -> int:
    """Global rank of this process, or 0 when no process group is
    initialized."""
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return int(torch.distributed.get_rank(group=torch.distributed.group.WORLD))
    return 0


def _spread_expert_ids(rows: int, topk: int, num_experts: int) -> torch.Tensor:
    """Valid, spread-out ids for padding rows.

    Padded tokens are masked out by the loss, but the MoE dispatcher still
    routes them.  Sending every pad row to expert 0 would create a hot expert
    and skew the all-to-all balance, so cycle through all experts like the
    Megatron ``fill_routing_replay`` pad helper.
    """
    if rows <= 0:
        return torch.empty((0, topk), dtype=torch.long)
    base = torch.arange(rows * topk, dtype=torch.long).reshape(rows, topk)
    return base % max(int(num_experts), 1)


class RouterReplayController:
    """Owns the per-layer rollout top-k ids for the current microbatch.

    The controller is referenced by every ``Qwen4ExpTextTopKRouter``
    (``module._routing_replay_controller``) and consumed by
    ``router_precision._qwen4_router_forward_fp32``.  A controller instance
    lives for the whole actor lifetime; ``begin_*`` / ``clear`` only swap the
    active microbatch payload.
    """

    def __init__(
        self,
        *,
        strict: bool = True,
        log_steps: int = 0,
        dump_dir: str | None = None,
    ) -> None:
        self.strict = bool(strict)
        self.log_steps = max(int(log_steps or 0), 0)
        self.dump_dir = dump_dir
        self.routers: dict[int, torch.nn.Module] = {}
        self._active: dict[int, torch.Tensor] | None = None
        self._logged_steps = 0
        self._dumped = False
        self._warned_layers: set[int] = set()
        self._padded_layers: set[int] = set()
        # Set by token_chunks._moe for one gate call: flattened replay rows
        # covered by the current token chunk (row-major/ packed layout).
        self._token_chunk_rows: torch.Tensor | None = None

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------
    def register(self, layer_idx: int, module: torch.nn.Module) -> None:
        existing = self.routers.get(layer_idx)
        if existing is not None and existing is not module:
            raise ValueError(
                f"routing replay: two different routers registered for layer {layer_idx}: "
                f"{type(existing).__name__} and {type(module).__name__}"
            )
        self.routers[layer_idx] = module

    @property
    def topk(self) -> int:
        topks = set()
        for layer_idx, module in self.routers.items():
            value = getattr(module, "top_k", None)
            if value is None:
                raise RuntimeError(f"routing replay: router for layer {layer_idx} has no top_k")
            topks.add(int(value))
        if not topks:
            raise RuntimeError("routing replay: no routers registered")
        if len(topks) != 1:
            raise RuntimeError(f"routing replay: routers disagree on top_k: {sorted(topks)}")
        return topks.pop()

    def _num_experts(self, layer_idx: int) -> int:
        module = self.routers[layer_idx]
        weight = getattr(module, "weight", None)
        if weight is not None and getattr(weight, "ndim", 0) >= 1:
            return int(weight.shape[0])
        num_experts = getattr(module, "num_experts", None)
        if num_experts is not None:
            return int(num_experts)
        logger.warning(
            "routing replay: cannot infer num_experts for layer %s; padding rows use expert 0",
            layer_idx,
        )
        return 1

    # ------------------------------------------------------------------
    # Active microbatch payload
    # ------------------------------------------------------------------
    def clear(self) -> None:
        self._active = None
        self._token_chunk_rows = None

    def set_token_chunk_rows(self, rows: torch.Tensor | None) -> None:
        """Restrict the next router call to these flattened replay rows.

        ``performance_ops.token_chunks`` splits the MoE input into fixed-size
        token chunks and calls the gate once per (batch row, chunk).  The gate
        alone cannot know which slice of the microbatch replay it is seeing;
        the chunk wrapper passes the absolute row indices here.
        """
        self._token_chunk_rows = rows

    def clear_token_chunk_rows(self) -> None:
        self._token_chunk_rows = None

    def _fail(self, message: str) -> None:
        if self.strict:
            raise ValueError(message)
        logger.warning("routing replay: %s", message)

    @staticmethod
    def _as_cpu_tensor(raw: Any) -> torch.Tensor:
        if isinstance(raw, torch.Tensor):
            return raw.detach().cpu()
        return torch.as_tensor(raw)

    def _reshape_sample(self, raw: Any, sample_index: int, seq_len: int) -> torch.Tensor | None:
        """Return ``[seq_len, num_layers, topk]`` with a padded last row.

        Returns ``None`` when non-strict replay cannot trust this sample's
        captured rows; the caller then disables replay for the whole microbatch
        instead of synthesizing expert 0 for labeled positions.
        """
        if raw is None:
            self._fail(
                f"sample {sample_index}: rollout_routed_experts is None. "
                "The rollout engine did not return routed experts; check "
                "SGLang's enable_return_routed_experts on the NPU image."
            )
            return torch.empty((0, 0, 0), dtype=torch.long)

        tensor = self._as_cpu_tensor(raw)
        topk = self.topk
        if tensor.ndim == 2:
            if tensor.shape[1] % topk:
                self._fail(
                    f"sample {sample_index}: flattened routed experts width {tensor.shape[1]} "
                    f"is not divisible by topk {topk}"
                )
                return torch.empty((0, 0, 0), dtype=torch.long)
            num_layers = tensor.shape[1] // topk
            tensor = tensor.reshape(tensor.shape[0], num_layers, topk)
        elif tensor.ndim != 3:
            self._fail(f"sample {sample_index}: expected 2D/3D routed experts, got {tuple(tensor.shape)}")
            return torch.empty((0, 0, 0), dtype=torch.long)

        rows, num_layers, sample_topk = tensor.shape
        if sample_topk != topk:
            self._fail(f"sample {sample_index}: routed experts topk {sample_topk} does not match router top_k {topk}")
            return torch.empty((0, 0, 0), dtype=torch.long)

        expected_rows = seq_len - 1
        if rows != expected_rows:
            message = (
                f"sample {sample_index}: routed experts has {rows} rows but the training "
                f"sequence has {seq_len} tokens (expected {expected_rows}); total_lengths "
                "and tokens disagree"
            )
            if self.strict:
                raise ValueError(f"routing replay: {message}")
            # Missing rows cover positions that may still be supervised.
            # Padding with zeros would replay expert 0 there and silently
            # change the gradient, so disable replay for this microbatch and
            # let the router compute its own top-k for every row (including
            # the unlabeled last token and batch padding).
            logger.warning("routing replay: %s; replay disabled for this microbatch", message)
            return None

        padded = torch.zeros((seq_len, num_layers, topk), dtype=torch.long)
        padded[:rows] = tensor.to(torch.long)
        return padded

    def _activate_from_samples(
        self,
        per_sample: Sequence[torch.Tensor],
        lengths: Sequence[int],
        *,
        mode: str,
        rollout_id: int | None,
        max_len: int | None,
        layout: DocumentLayout | None = None,
    ) -> None:
        if not per_sample:
            return
        num_layers = int(per_sample[0].shape[1])
        max_layer = max(self.routers)
        if max_layer >= num_layers:
            self._fail(
                f"{mode}: routed experts has {num_layers} layers but the model has a "
                f"router at layer {max_layer}; the rollout capture and the training "
                "model disagree on the layer count"
            )
            return

        active: dict[int, torch.Tensor] = {}
        for layer_idx in sorted(self.routers):
            if layer_idx >= num_layers:
                if self.strict:
                    raise ValueError(
                        f"routing replay: layer {layer_idx} is outside the routed experts' {num_layers} layers"
                    )
                logger.warning(
                    "routing replay: layer %s outside routed experts' %s layers; skipped",
                    layer_idx,
                    num_layers,
                )
                continue

            num_experts = self._num_experts(layer_idx)
            topk = self.topk
            if mode == "padded":
                assert max_len is not None
                layer_rows = _spread_expert_ids(len(per_sample) * max_len, topk, num_experts).reshape(
                    len(per_sample), max_len, topk
                )
                for row, (sample, length) in enumerate(zip(per_sample, lengths)):
                    layer_rows[row, :length] = sample[:, layer_idx, :]
                    # The last token has no next-token label; keep its routing
                    # spread instead of sending every sample to expert 0.
                    if length > 0:
                        layer_rows[row, length - 1] = _spread_expert_ids(1, topk, num_experts)[0]
                active[layer_idx] = layer_rows.reshape(len(per_sample) * max_len, topk)
            else:
                # Packed: documents are concatenated without extra padding; only
                # the per-sample last-token row needs a valid spread.
                flat = torch.cat([sample[:, layer_idx, :] for sample in per_sample], dim=0)
                offset = 0
                for length in lengths:
                    if length > 0:
                        flat[offset + length - 1] = _spread_expert_ids(1, topk, num_experts)[0]
                    offset += length
                active[layer_idx] = flat

            layer_tensor = active[layer_idx]
            if layer_tensor.numel() and (int(layer_tensor.min()) < 0 or int(layer_tensor.max()) >= num_experts):
                self._fail(
                    f"layer {layer_idx}: routed expert ids are outside [0, {num_experts}); "
                    "the rollout capture may be using physical ids (EPLB) or a different "
                    "expert layout"
                )
                active.pop(layer_idx, None)
                continue

        if layout is not None and layout.cp_size > 1:
            for layer_idx, tensor in active.items():
                local = layout.shard(tensor, dim=0, fill=-1)
                padding = local[:, 0].eq(-1)
                local[padding] = _spread_expert_ids(int(padding.sum()), self.topk, self._num_experts(layer_idx))
                active[layer_idx] = local

        self._active = {layer: tensor.to(dtype=torch.long) for layer, tensor in active.items()}
        self._log(mode, lengths, num_layers, rollout_id)
        self._maybe_dump(mode, rollout_id)

    def begin_padded(
        self,
        rollout_data: Mapping[str, Any],
        microbatch: Sequence[int],
        max_len: int,
        device: torch.device,
        *,
        rollout_id: int | None = None,
        cp_size: int = 1,
    ) -> bool:
        """Prepare replay for ``_pad_batch`` (unpacked) microbatches."""
        self.clear()
        if cp_size != 1:
            raise NotImplementedError(
                "routing replay with Ulysses CP is not implemented for fsdp_turbo; "
                "run RL with ulysses_parallel_size == 1 or disable routing replay"
            )
        replay = self._replay_list(rollout_data)
        if replay is None:
            return False
        if not microbatch:
            return False
        try:
            per_sample = [
                self._reshape_sample(replay[i], i, int(rollout_data["total_lengths"][i])) for i in microbatch
            ]
        except (IndexError, KeyError) as exc:
            self._fail(f"padded: cannot read rollout_routed_experts for microbatch {microbatch}: {exc}")
            return False
        lengths = [int(rollout_data["total_lengths"][i]) for i in microbatch]
        if any(tensor is None or tensor.numel() == 0 for tensor in per_sample):
            return False
        self._activate_from_samples(
            per_sample,
            lengths,
            mode="padded",
            rollout_id=rollout_id,
            max_len=int(max_len),
        )
        if self._active is not None:
            self._active = {layer: tensor.to(device=device) for layer, tensor in self._active.items()}
        return self._active is not None

    def begin_packed(
        self,
        rollout_data: Mapping[str, Any],
        indices: Sequence[int],
        lengths: Sequence[int],
        device: torch.device,
        *,
        rollout_id: int | None = None,
        cp_size: int = 1,
        layout: DocumentLayout | None = None,
    ) -> bool:
        """Prepare replay in the model's local packed document order."""
        self.clear()
        if layout is None and cp_size != 1:
            raise ValueError("Packed routing replay with Ulysses CP requires a document layout")
        if layout is not None and (layout.cp_size != cp_size or layout.lengths != tuple(lengths)):
            raise ValueError("Packed routing replay geometry must match the model document layout")
        replay = self._replay_list(rollout_data)
        if replay is None:
            return False
        if not indices:
            return False
        try:
            per_sample = [self._reshape_sample(replay[i], i, int(length)) for i, length in zip(indices, lengths)]
        except (IndexError, KeyError) as exc:
            self._fail(f"packed: cannot read rollout_routed_experts for microbatch {indices}: {exc}")
            return False
        if any(tensor is None or tensor.numel() == 0 for tensor in per_sample):
            return False
        self._activate_from_samples(
            per_sample,
            [int(length) for length in lengths],
            mode="packed",
            rollout_id=rollout_id,
            max_len=None,
            layout=layout,
        )
        if self._active is not None:
            self._active = {layer: tensor.to(device=device) for layer, tensor in self._active.items()}
        return self._active is not None

    # ------------------------------------------------------------------
    # Router-side API
    # ------------------------------------------------------------------
    def get(self, layer_idx: int | None, num_rows: int) -> torch.Tensor | None:
        """Return the recorded ``[num_rows, top_k]`` ids for one router
        call."""
        if self._active is None or layer_idx is None:
            return None
        tensor = self._active.get(layer_idx)
        if tensor is None:
            if self.strict:
                raise RuntimeError(
                    f"routing replay is active but has no rows for layer {layer_idx}; "
                    "the layer->router mapping is inconsistent"
                )
            if layer_idx not in self._warned_layers:
                self._warned_layers.add(layer_idx)
                logger.warning("routing replay: no rows for layer %s; falling back to topk", layer_idx)
            return None
        rows = self._token_chunk_rows
        if rows is not None:
            # Token-chunk MoE: the replay tensor covers the whole microbatch,
            # while this gate call only sees one chunk. Gather the rows that
            # belong to this (batch row, chunk) and pad the trailing rows.
            total = tensor.shape[0]
            if rows.numel():
                rows = rows.to(device=tensor.device, dtype=torch.long)
                rows = rows[(rows >= 0) & (rows < total)]
            gathered = tensor.index_select(0, rows) if rows.numel() else tensor[:0]
            pad_rows = num_rows - gathered.shape[0]
            if pad_rows > 0:
                pad = _spread_expert_ids(pad_rows, self.topk, self._num_experts(layer_idx)).to(
                    device=tensor.device, dtype=tensor.dtype
                )
                gathered = torch.cat([gathered, pad], dim=0)
            elif pad_rows < 0:
                gathered = gathered[:num_rows]
            if layer_idx not in self._padded_layers and pad_rows != 0:
                self._padded_layers.add(layer_idx)
                logger.info(
                    "[fsdp_turbo] routing replay: layer %s token-chunk rows=%d -> %d",
                    layer_idx,
                    int(rows.numel()) if rows is not None else 0,
                    num_rows,
                )
            return gathered
        if tensor.shape[0] < num_rows:
            # FSDPTurbo's token-chunk MoE pads each chunk to a fixed size before
            # calling the router. The trailing rows are masked out by the loss,
            # but the router still sees them. Spread their ids like any other
            # padding row so the all-to-all stays balanced.
            pad_rows = num_rows - tensor.shape[0]
            num_experts = self._num_experts(layer_idx)
            pad = _spread_expert_ids(pad_rows, self.topk, num_experts).to(device=tensor.device, dtype=tensor.dtype)
            original_rows = tensor.shape[0]
            tensor = torch.cat([tensor, pad], dim=0)
            self._active[layer_idx] = tensor
            if layer_idx not in self._padded_layers:
                self._padded_layers.add(layer_idx)
                logger.info(
                    "[fsdp_turbo] routing replay: layer %s padded %d -> %d rows for token-chunk alignment",
                    layer_idx,
                    original_rows,
                    num_rows,
                )
            return tensor
        if tensor.shape[0] != num_rows:
            message = f"layer {layer_idx}: replay has {tensor.shape[0]} rows but the router sees {num_rows} tokens"
            if self.strict:
                raise ValueError(f"routing replay: {message}")
            logger.warning("routing replay: %s; falling back to topk", message)
            return None
        return tensor

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _replay_list(self, rollout_data: Mapping[str, Any]) -> Sequence[Any] | None:
        replay = rollout_data.get("rollout_routed_experts")
        if replay is None:
            self._fail(
                "rollout_routed_experts is missing from rollout_data. "
                "The rollout engine did not return routed experts; verify "
                "enable_return_routed_experts and that the samples reached TQ."
            )
            return None
        return replay

    def _log(
        self,
        mode: str,
        lengths: Sequence[int],
        num_layers: int,
        rollout_id: int | None,
    ) -> None:
        if not self.log_steps or self._logged_steps >= self.log_steps:
            return
        self._logged_steps += 1
        logger.info(
            "[fsdp_turbo] routing replay (%s): rollout=%s samples=%d tokens=%d layers=%d topk=%d",
            mode,
            rollout_id,
            len(lengths),
            int(sum(lengths)),
            num_layers,
            self.topk,
        )

    def _maybe_dump(self, mode: str, rollout_id: int | None) -> None:
        if not self.dump_dir or self._dumped or self._active is None:
            return
        self._dumped = True
        os.makedirs(self.dump_dir, exist_ok=True)
        # _dumped is process-local; ranks sharing a dump directory must not
        # overwrite each other's first microbatch or the dump is unusable for
        # locating a replay divergence on a specific rank.
        path = os.path.join(self.dump_dir, f"routing_replay_rollout{rollout_id}_{mode}_rank{_global_rank()}.pt")
        torch.save({layer: tensor.detach().cpu() for layer, tensor in self._active.items()}, path)
        logger.info("[fsdp_turbo] routing replay dump written to %s", path)


def _glm5_next_router_forward_replay(
    self: torch.nn.Module, hidden_states: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Replay rollout top-k expert ids on ``Glm5NextTextTopkRouter`` while
    keeping the FP32 sigmoid gate weights differentiable."""
    controller = getattr(self, "_routing_replay_controller", None)
    layer_idx = getattr(self, "_routing_replay_layer_idx", None)
    if controller is None or layer_idx is None:
        return self._relax_original_forward(hidden_states)
    flat = hidden_states.view(-1, self.hidden_dim)
    recorded_indices = controller.get(layer_idx, flat.shape[0])
    if recorded_indices is None:
        return self._relax_original_forward(hidden_states)
    with torch.autocast(device_type=flat.device.type, enabled=False):
        router_logits = F.linear(flat.type(torch.float32), self.weight.type(torch.float32))
        scores = router_logits.sigmoid()
        topk_weights = scores.gather(1, recorded_indices)
        if self.norm_topk_prob:
            denominator = topk_weights.sum(dim=-1, keepdim=True) + 1e-20
            topk_weights = topk_weights / denominator
        topk_weights = topk_weights * self.routed_scaling_factor
    return router_logits, topk_weights, recorded_indices


def install_router_replay(model: torch.nn.Module, args: Any) -> RouterReplayController:
    """Attach a replay controller to every supported MoE router
    (``Qwen4ExpTextTopKRouter`` and ``Glm5NextTextTopkRouter``).

    ``model`` is the FSDPTurbo wrapper (``self.turbo``) or the underlying HF
    module; ``getattr(model, "model", model)`` unwraps it.  For Qwen4-Exp the
    FP32 router patch must already be installed; for GLM-5.3-Flash
    (``Glm5NextTextTopkRouter``) this helper wraps ``forward`` directly with
    ``_glm5_next_router_forward_replay`` while preserving its FP32 sigmoid
    routing math.
    """
    distributed = getattr(getattr(model, "config", None), "distributed", None)
    performance = getattr(getattr(model, "config", None), "relax_performance", None)
    if int(getattr(distributed, "ulysses_parallel_size", 1) or 1) > 1 and not getattr(
        performance, "use_packing", False
    ):
        raise ValueError(
            "--use-rollout-routing-replay with distributed.ulysses_parallel_size>1 requires use_packing: "
            "only the packed path shards replay rows through the document layout"
        )
    if not Envs.RELAX_SFT_ROUTER_FP32:
        raise RuntimeError(
            "fsdp_turbo routing replay requires RELAX_SFT_ROUTER_FP32=1 "
            "(the replay-aware router implementation lives in router_precision.py)"
        )
    if getattr(args, "sglang_enable_eplb", False):
        # EPLB replay requires routed_ids captured before
        # topk_ids_logical_to_physical(). #928's 9b4f4d02 NPU source does this;
        # the older v0.5.22 image pinned in this checkout captures after the
        # mapping. The per-layer id-range check only validates bounds and
        # cannot distinguish an in-range physical permutation from logical
        # ids, so the capture order remains a deployment prerequisite.
        logger.info("routing replay: EPLB enabled; requires pre-mapping logical id capture")

    try:
        from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextTopKRouter
    except ImportError:
        Qwen4ExpTextTopKRouter = ()

    controller = RouterReplayController(
        strict=not bool(args.routing_replay_allow_mismatch),
        log_steps=int(args.routing_replay_log_steps or 0),
        dump_dir=args.routing_replay_dump_dir,
    )

    base_model = getattr(model, "model", model)
    skipped_mtp = 0
    for name, module in base_model.named_modules():
        # Accept both the transformers class and the consolidated FSDPTurbo class
        # of the same name (some images import the model from a different module).
        cls_name = type(module).__name__
        is_qwen4 = bool(Qwen4ExpTextTopKRouter) and isinstance(module, Qwen4ExpTextTopKRouter)
        is_qwen4 = is_qwen4 or cls_name == "Qwen4ExpTextTopKRouter"
        is_glm5_next = cls_name == "Glm5NextTextTopkRouter"
        if not (is_qwen4 or is_glm5_next):
            continue
        if _is_mtp_name(name):
            skipped_mtp += 1
            continue
        layer_idx = _parse_layer_idx(name)
        if layer_idx is None:
            if controller.strict:
                raise ValueError(f"routing replay: cannot parse a decoder layer index from router name {name!r}")
            logger.warning("routing replay: cannot parse layer index from %r; skipped", name)
            continue
        module._routing_replay_controller = controller
        module._routing_replay_layer_idx = layer_idx
        if is_glm5_next:
            if not hasattr(module, "_relax_original_forward"):
                module._relax_original_forward = module.forward
            module.forward = MethodType(_glm5_next_router_forward_replay, module)
        controller.register(layer_idx, module)

    if not controller.routers:
        raise RuntimeError(
            "routing replay: no supported MoE router modules (Qwen4ExpTextTopKRouter / Glm5NextTextTopkRouter) "
            "found; check the model class and the RELAX_SFT_ROUTER_FP32 patch order"
        )

    logger.info(
        "[fsdp_turbo] routing replay enabled: layers=%s topk=%d skipped_mtp=%d strict=%s",
        sorted(controller.routers),
        controller.topk,
        skipped_mtp,
        controller.strict,
    )
    return controller
