# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Audit selected Qwen4 SFT optimizer updates without instrumenting steady-
state steps."""

import hashlib
import json
import math
import os
import pickle
import random
import sys
from argparse import Namespace
from collections.abc import Callable
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from torch import Tensor


_TABLE = "per_layer_embedding.ple_embedding.ngram_embedding"
_MTP_TARGETS = {
    "projection": (".e_proj.weight", ".h_proj.weight"),
    "attention": (".self_attention.linear_proj.weight",),
    "expert": (".mlp.experts.linear_fc1.", ".mlp.experts.local_experts."),
}
_PENDING = "_relax_qwen4_sft_gate_pending"
_SCHEDULE_PENDING = "_relax_qwen4_sft_gate_schedule_pending"
_ATEN_ENV = "QWEN4_SFT_GATE_ATEN_DETERMINISTIC"
_DISABLE_UNINITIALIZED_FILL_ENV = "QWEN4_SFT_GATE_DISABLE_UNINITIALIZED_FILL"
_ROUNDTRIP_ENV = "QWEN4_SFT_GATE_ROUNDTRIP_SAVE_DIR"
_TRACE_ENV = "QWEN4_SFT_GATE_TRACE_DIR"
_TRACE_ALL_INPUTS_ENV = "QWEN4_SFT_GATE_TRACE_ALL_INPUTS"
_ROUTER_GRAD_ENV = "QWEN4_SFT_GATE_ROUTER_GRAD_DIR"
_COUNT_QSA_ENV = "QWEN4_SFT_GATE_COUNT_QSA"
_MOE_WARMED = "_relax_qwen4_sft_gate_moe_warmed"
_ROUTER = "language_model.decoder.layers.0.mlp.router.weight"
_BATCH_FIELDS = (
    "tokens",
    "unsplit_tokens",
    "unconcat_tokens",
    "pre_shifted_labels",
    "unconcat_pre_shifted_labels",
    "full_loss_masks",
    "loss_masks",
    "padding_mask",
    "unsplit_attention_mask",
    "total_lengths",
    "response_lengths",
    "padded_total_lengths",
    "cp_output_is_zigzag",
    "max_seq_lens",
    "dynamic_cp_size",
    "dynamic_cp_rank",
    "selective_logit_rows",
    "__is_dummy__",
)
_PACKED_FIELDS = (
    "qkv_format",
    "cu_seqlens_q",
    "cu_seqlens_kv",
    "cu_seqlens_q_padded",
    "cu_seqlens_kv_padded",
    "max_seqlen_q",
    "max_seqlen_kv",
    "valid_seqlens_q_cpu",
    "qsa_select_offsets_cpu",
    "qsa_stage2_valid_lengths",
    "qsa_stage2_layout_cpu",
    "cp_partition_mode",
    "local_cp_size",
)
_GPT_FIELDS = ("input_ids", "position_ids", "attention_mask", "loss_mask", "padding_mask", "labels")
_VL_FIELDS = ("input_ids", "attention_mask", "pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw")
_TRACE_CONTEXT_ENV = (
    "CUDA_VISIBLE_DEVICES",
    "RELAX_KERNEL_CACHE_LOCAL_DIR",
    "TRITON_CACHE_DIR",
    "TRITON_CACHE_AUTOTUNING",
    "FLA_CACHE_RESULTS",
    "NCCL_ALGO",
    "CUBLAS_WORKSPACE_CONFIG",
    "NVTE_ALLOW_NONDETERMINISTIC_ALGO",
)


def _trace_fingerprint(value: Any) -> Any:
    import torch

    if isinstance(value, torch.Tensor):
        raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        return {"dtype": str(value.dtype), "shape": list(value.shape), "sha256": hashlib.sha256(raw).hexdigest()}
    if isinstance(value, (tuple, list)):
        return [_trace_fingerprint(item) for item in value]
    if isinstance(value, dict):
        return {key: _trace_fingerprint(item) for key, item in value.items()}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"Unsupported Qwen4 trace field type: {type(value).__name__}")


def _trace_fields(values: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {key: _trace_fingerprint(values[key]) for key in keys if key in values}


def _trace_packed(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    return _trace_fields(vars(value), _PACKED_FIELDS)


def _trace_execution_context(parameter: "Tensor") -> dict[str, Any]:
    import torch
    import triton

    context = {
        "triton_cache_dir": str(triton.knobs.cache.dir),
        "env": {name: os.environ.get(name) for name in _TRACE_CONTEXT_ENV},
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }
    if parameter.is_cuda:
        props = torch.cuda.get_device_properties(parameter.device)
        uuid = getattr(props, "uuid", None)
        context["gpu"] = {
            "name": props.name,
            "uuid": str(uuid) if uuid is not None else None,
            "capability": [props.major, props.minor],
        }
    return context


def _trace_tensor_layout(tensor: "Tensor") -> dict[str, Any]:
    return {
        "dtype": str(tensor.dtype),
        "shape": list(tensor.shape),
        "stride": list(tensor.stride()),
        "device_type": tensor.device.type,
        "requires_grad": tensor.requires_grad,
    }


def _trace_live_model(model: Any) -> dict[str, Any]:
    records: dict[str, dict[str, Any]] = {"parameters": {}, "buffers": {}, "excluded_buffers": {}}
    logical_bytes = dict.fromkeys(records, 0)
    largest_hashed_tensor_bytes = 0
    for kind, tensors in (
        ("parameters", model.named_parameters(remove_duplicate=False)),
        ("buffers", model.named_buffers(remove_duplicate=False)),
    ):
        for name, tensor in tensors:
            entry = _trace_tensor_layout(tensor)
            size = tensor.numel() * tensor.element_size()
            if kind == "buffers" and name.endswith(f"{_TABLE}.weight"):
                if tensor.device.type != "cpu":
                    raise ValueError(f"Expected a CPU n-gram lookup buffer for Qwen4 trace: {name}")
                entry["reason"] = "large_cpu_ngram_lookup_covered_by_separate_native_frozen_table_check"
                records["excluded_buffers"][name] = entry
                logical_bytes["excluded_buffers"] += size
                continue
            entry["sha256"] = _trace_fingerprint(tensor)["sha256"]
            records[kind][name] = entry
            logical_bytes[kind] += size
            largest_hashed_tensor_bytes = max(largest_hashed_tensor_bytes, size)
    return {
        **records,
        "logical_bytes": logical_bytes,
        "largest_hashed_tensor_bytes": largest_hashed_tensor_bytes,
    }


def _trace_rng(parameter: "Tensor") -> dict[str, Any]:
    import numpy as np
    import torch
    from megatron.core.tensor_parallel.random import get_cuda_rng_tracker

    tracker = get_cuda_rng_tracker().get_states()
    if not tracker:
        raise RuntimeError("Qwen4 full input trace found an empty MCore CUDA RNG tracker")
    return {
        "python": hashlib.sha256(pickle.dumps(random.getstate(), protocol=4)).hexdigest(),
        "numpy": hashlib.sha256(pickle.dumps(np.random.get_state(), protocol=4)).hexdigest(),
        "torch_cpu": _trace_fingerprint(torch.get_rng_state()),
        "torch_cuda": _trace_fingerprint(torch.cuda.get_rng_state(parameter.device)),
        "mcore_cuda_tracker": {
            name: _trace_fingerprint(state.get_state() if isinstance(state, torch.Generator) else state)
            for name, state in tracker.items()
        },
    }


def _trace_router_before_forward(parameter: "Tensor") -> dict[str, Any]:
    gradient = getattr(parameter, "main_grad", None)
    if gradient is None or gradient.shape != parameter.shape:
        raise RuntimeError("Missing or incompatible Qwen4 router main_grad before first forward")
    host_gradient = gradient.detach().cpu()
    return {
        **_trace_tensor_layout(gradient),
        "sha256": _trace_fingerprint(host_gradient)["sha256"],
        "nonzero_count": int(host_gradient.count_nonzero()),
    }


def _owned_router_gradient(parameter: "Tensor", optimizer: Any) -> tuple[int, list[int], "Tensor"] | None:
    children = getattr(optimizer, "chained_optimizers", [optimizer])
    owners = []
    for index, child in enumerate(children):
        mapping = getattr(child, "model_param_gbuf_map", None)
        if mapping is None or not callable(getattr(child, "_get_model_param_range_map", None)):
            raise TypeError(f"Unsupported optimizer child for Qwen4 router trace: {type(child).__name__}")
        if parameter in mapping:
            owners.append((index, child._get_model_param_range_map(parameter)["param"]))
    if not owners:
        return None
    if len(owners) != 1:
        raise RuntimeError("More than one optimizer child owns the Qwen4 router parameter on this rank")

    index, interval = owners[0]
    grad = parameter.main_grad
    if grad.shape != parameter.shape or not 0 <= interval.start < interval.end <= grad.numel():
        raise RuntimeError("Invalid finalized router gradient shard")
    # DDP reduce-scatter only finalizes the slice copied by DistributedOptimizer.
    return index, [interval.start, interval.end], grad.view(-1)[interval.start : interval.end]


def _trace_router_gradient(parameter: "Tensor", optimizer: Any) -> dict[str, Any]:
    owned = _owned_router_gradient(parameter, optimizer)
    if owned is None:
        return {"owned": False}
    index, interval, shard = owned
    return {"owned": True, "child": index, "range": interval, **_trace_fingerprint(shard)}


class _StepTrace:
    def __init__(
        self,
        directory: str,
        rank: int,
        model: list[Any],
        optimizer: Any,
        errors: list[str],
        trace_all_inputs: bool = False,
    ) -> None:
        import torch
        from megatron.core import mpu

        self.path = Path(directory) / f"rollout-000003-rank-{rank:02d}.json"
        if not self.path.is_absolute() or self.path.parent.is_symlink():
            raise ValueError("Qwen4 trace requires an absolute, non-symlink directory")
        if self.path.exists() or self.path.is_symlink():
            raise FileExistsError(f"Qwen4 trace already exists: {self.path}")
        (root,) = model
        while hasattr(root, "module"):
            root = root.module
        (parameter,) = (p for name, p in root.named_parameters() if name == _ROUTER)
        if not parameter.requires_grad or parameter.dtype != torch.bfloat16:
            raise ValueError("Qwen4 trace requires a trainable BF16 main layer 0 router")
        self.model = root
        self.parameter = parameter
        self.optimizer = optimizer
        self.errors = errors
        self.cleanup = ExitStack()
        self.hashes = {
            name: hashlib.sha256() for name in ("batches", "language_model", "main_ce_targets_before_row_selection")
        }
        if trace_all_inputs:
            self.hashes["vision_language_model"] = hashlib.sha256()
            self.hashes["language_model_decoder_input"] = hashlib.sha256()
        self.counts = dict.fromkeys(self.hashes, 0)
        self.trace_all_inputs = trace_all_inputs
        self.full_input_trace = None
        self.decoder_input_presence = dict.fromkeys(("missing", "none", "tensor"), 0)
        self._first_batch_seen = False
        self.first_vl = None
        self.first_gpt = None
        self.gradient = None
        self.identity = {
            "rank": rank,
            "tp_rank": mpu.get_tensor_model_parallel_rank(),
            "cp_rank": mpu.get_context_parallel_rank(),
            "dp_rank": mpu.get_data_parallel_rank(),
            "dp_cp_rank": mpu.get_data_parallel_rank(with_context_parallel=True),
            "ep_rank": mpu.get_expert_model_parallel_rank(),
        }
        self.weight = _trace_fingerprint(parameter)

    def _record(self, stream: str, value: Any) -> None:
        self.hashes[stream].update(json.dumps(value, sort_keys=True, separators=(",", ":")).encode() + b"\n")
        self.counts[stream] += 1

    def install(self) -> None:
        from relax.backends.megatron import loss as loss_backend
        from relax.backends.megatron import model as model_backend

        def collect_batch(*args: Any, **kwargs: Any) -> Any:
            try:
                batch = get_batch(*args, **kwargs)
            except BaseException:
                self.cleanup.close()
                raise
            try:
                if self.trace_all_inputs and not self._first_batch_seen:
                    self._first_batch_seen = True
                    self.full_input_trace = {
                        "capture_boundary": "after_first_get_batch_before_model_forward",
                        "rng": _trace_rng(self.parameter),
                        "router_main_grad_before_forward": _trace_router_before_forward(self.parameter),
                        "live_model": _trace_live_model(self.model),
                        "decoder_input_presence": self.decoder_input_presence,
                    }
                record = _trace_fields(batch, _BATCH_FIELDS)
                for field in ("packed_seq_params", "vlm_packed_seq_params"):
                    record[field] = _trace_packed(batch.get(field))
                if "unconcat_tokens" not in record or "loss_masks" not in record:
                    raise RuntimeError("Missing materialized SFT token or supervision fields")
                self._record("batches", record)
            except Exception as exc:
                self.errors.append(f"Qwen4 trace batch: {exc}")
            return batch

        def collect_targets(*args: Any, **kwargs: Any) -> Any:
            labels = []
            try:
                for pair in get_responses(*args, **kwargs):
                    try:
                        labels.append(_trace_fingerprint(pair[1]))
                    except Exception as exc:
                        self.errors.append(f"Qwen4 trace CE target: {exc}")
                    yield pair
            except BaseException:
                self.cleanup.close()
                raise
            self._record("main_ce_targets_before_row_selection", labels)

        def collect_vl(_module: Any, _args: Any, kwargs: dict[str, Any]) -> None:
            if self.trace_all_inputs or self.first_vl is None:
                try:
                    record = _trace_fields(kwargs, _VL_FIELDS)
                    if self.first_vl is None:
                        self.first_vl = record
                    if self.trace_all_inputs:
                        self._record("vision_language_model", record)
                except Exception as exc:
                    surface = "VL inputs" if self.trace_all_inputs else "first VL input"
                    self.errors.append(f"Qwen4 trace {surface}: {exc}")

        def collect_gpt(_module: Any, _args: Any, kwargs: dict[str, Any]) -> None:
            try:
                if kwargs.get("position_ids") is None or kwargs.get("packed_seq_params") is None:
                    raise RuntimeError("Missing GPT MRoPE positions or packed metadata")
                record = _trace_fields(kwargs, _GPT_FIELDS)
                record["packed_seq_params"] = _trace_packed(kwargs["packed_seq_params"])
                record["mtp"] = _trace_fields(
                    kwargs.get("mtp_kwargs") or {}, ("mtp_labels", "labels_are_shifted", "mtp_input_mask")
                )
                first_record = record
                if self.trace_all_inputs:
                    # Qwen3VLModel passes its fused, CP/SP-local embeddings as a GPT keyword.
                    decoder_input = kwargs.get("decoder_input")
                    presence = "missing" if "decoder_input" not in kwargs else "none"
                    decoder_record: dict[str, Any] = {"presence": presence}
                    if decoder_input is not None:
                        presence = "tensor"
                        decoder_record = {
                            "presence": presence,
                            "value": {
                                **_trace_fingerprint(decoder_input),
                                "stride": list(decoder_input.stride()),
                            },
                        }
                    self.decoder_input_presence[presence] += 1
                    self._record("language_model_decoder_input", decoder_record)
                    if self.first_gpt is None:
                        first_record = {**record, "decoder_input": decoder_record}
                if self.first_gpt is None:
                    self.first_gpt = first_record
                self._record("language_model", record)
            except Exception as exc:
                self.errors.append(f"Qwen4 trace GPT inputs: {exc}")

        def close_on_failed_forward(_module: Any, _args: Any, output: Any) -> None:
            if output is None:
                self.cleanup.close()

        get_batch = model_backend.get_batch
        get_responses = loss_backend.get_responses
        self.cleanup.callback(self.model.register_forward_pre_hook(collect_vl, with_kwargs=True).remove)
        self.cleanup.callback(self.model.register_forward_hook(close_on_failed_forward, always_call=True).remove)
        self.cleanup.callback(
            self.model.language_model.register_forward_pre_hook(collect_gpt, with_kwargs=True).remove
        )
        self.cleanup.callback(setattr, model_backend, "get_batch", get_batch)
        self.cleanup.callback(setattr, loss_backend, "get_responses", get_responses)
        model_backend.get_batch = collect_batch
        loss_backend.get_responses = collect_targets

    def before_adam(self) -> None:
        self.cleanup.close()
        self.gradient = _trace_router_gradient(self.parameter, self.optimizer)

    def write(self, optimizer_samples: int) -> dict[str, Any]:
        if (
            not self.counts["batches"]
            or len(set(self.counts.values())) != 1
            or not self.first_vl
            or not self.first_gpt
            or self.gradient is None
            or (self.trace_all_inputs and self.full_input_trace is None)
        ):
            raise RuntimeError(f"Qwen4 trace is missing a required surface: pack counts={self.counts}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        report = {
            **self.identity,
            "rollout_id": 3,
            "step_id": 0,
            "optimizer_samples": optimizer_samples,
            "execution_context": _trace_execution_context(self.parameter),
            "router": _ROUTER,
            "router_pre_weight": self.weight,
            "router_finalized_owned_pre_adam_grad": self.gradient,
            "ordered_pack_digests": {
                name: {"count": self.counts[name], "sha256": digest.hexdigest()}
                for name, digest in self.hashes.items()
            },
            "first_pack_vl_inputs": self.first_vl,
            "first_pack_language_model_inputs": self.first_gpt,
            **({"full_input_trace": self.full_input_trace} if self.trace_all_inputs else {}),
        }
        with self.path.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
        return {"path": str(self.path), "router_grad_owned": self.gradient["owned"]}


class _RouterGradientTrace:
    """Capture the real local and reduced layer-zero router gradients for one
    rollout."""

    def __init__(self, directory: str, rank: int, model: list[Any], optimizer: Any) -> None:
        import torch
        from megatron.core import mpu

        root = Path(directory)
        self.path = root / f"rollout-000003-rank-{rank:02d}"
        if not root.is_absolute() or root.is_symlink():
            raise ValueError("Qwen4 router gradient trace requires an absolute, non-symlink root")
        if self.path.exists() or self.path.is_symlink():
            raise FileExistsError(f"Qwen4 router gradient trace already exists: {self.path}")
        (chunk,) = model
        root_model = chunk
        while hasattr(root_model, "module"):
            root_model = root_model.module
        (self.parameter,) = (p for name, p in root_model.named_parameters() if name == _ROUTER)
        if (
            not self.parameter.requires_grad
            or self.parameter.dtype != torch.bfloat16
            or tuple(self.parameter.shape) != (256, 2048)
        ):
            raise ValueError("Qwen4 router trace requires the trainable BF16 [256, 2048] layer-zero router")
        self.bucket = chunk.param_to_bucket_group[self.parameter]
        self.optimizer = optimizer
        self.identity = {
            "rank": rank,
            "tp_rank": mpu.get_tensor_model_parallel_rank(),
            "cp_rank": mpu.get_context_parallel_rank(),
            "dp_rank": mpu.get_data_parallel_rank(),
            "dp_cp_rank": mpu.get_data_parallel_rank(with_context_parallel=True),
        }
        self.expected_packs = 0
        self.pack_digests: list[str] = []
        self.raw_gradients: list[tuple[dict[str, Any], bytes]] = []
        self.pre_reduce: tuple[dict[str, Any], bytes] | None = None

    @staticmethod
    def _snapshot(tensor: "Tensor") -> tuple[dict[str, Any], bytes]:
        import torch

        data = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        return {
            "dtype": str(tensor.dtype),
            "shape": list(tensor.shape),
            "sha256": hashlib.sha256(data).hexdigest(),
        }, data

    def install(self, cleanup: ExitStack, num_microbatches: int) -> None:
        import torch

        from relax.backends.megatron import model as model_backend

        if not isinstance(num_microbatches, int) or num_microbatches <= 0 or self.expected_packs:
            raise ValueError(f"Unexpected Qwen4 router trace microbatch window: {num_microbatches}")
        self.expected_packs = num_microbatches
        get_batch = model_backend.get_batch
        start_grad_sync = self.bucket.start_grad_sync

        @wraps(get_batch)
        def collect_batch(*args: Any, **kwargs: Any) -> Any:
            batch = get_batch(*args, **kwargs)
            if len(self.pack_digests) != len(self.raw_gradients) or len(self.pack_digests) >= self.expected_packs:
                raise RuntimeError("Unexpected Qwen4 router trace pack order")
            fields = _trace_fields(batch, ("unconcat_tokens", "loss_masks", "pre_shifted_labels"))
            if "unconcat_tokens" not in fields or "loss_masks" not in fields:
                raise RuntimeError("Missing tokens or loss masks in Qwen4 router trace")
            encoded = json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()
            self.pack_digests.append(hashlib.sha256(encoded).hexdigest())
            return batch

        def collect_raw(gradient: "Tensor") -> "Tensor":
            if (
                len(self.raw_gradients) + 1 != len(self.pack_digests)
                or gradient.shape != self.parameter.shape
                or gradient.dtype != torch.bfloat16
            ):
                raise RuntimeError("Unexpected raw BF16 Qwen4 router gradient or unmatched microbatch")
            self.raw_gradients.append(self._snapshot(gradient))
            return gradient

        @wraps(start_grad_sync)
        def collect_pre_reduce(*args: Any, **kwargs: Any) -> Any:
            gradient = self.parameter.main_grad
            if (
                self.pre_reduce is not None
                or len(self.raw_gradients) != self.expected_packs
                or gradient.shape != self.parameter.shape
                or gradient.dtype != torch.float32
            ):
                raise RuntimeError("Unexpected FP32 Qwen4 router gradient or duplicate bucket reduction")
            self.pre_reduce = self._snapshot(gradient)
            return start_grad_sync(*args, **kwargs)

        cleanup.callback(self.parameter.register_hook(collect_raw).remove)
        cleanup.callback(setattr, model_backend, "get_batch", get_batch)
        if "start_grad_sync" in vars(self.bucket):
            cleanup.callback(setattr, self.bucket, "start_grad_sync", vars(self.bucket)["start_grad_sync"])
        else:
            cleanup.callback(delattr, self.bucket, "start_grad_sync")
        model_backend.get_batch = collect_batch
        self.bucket.start_grad_sync = collect_pre_reduce

    def write(self) -> dict[str, Any]:
        import torch

        if self.pre_reduce is None or len(self.raw_gradients) != self.expected_packs:
            raise RuntimeError("Incomplete Qwen4 router gradient boundary trace")
        owned = _owned_router_gradient(self.parameter, self.optimizer)
        finalized = None
        if owned is not None:
            child, interval, shard = owned
            if interval != [0, self.parameter.numel()] or shard.dtype != torch.float32:
                raise RuntimeError("Unexpected Qwen4 finalized FP32 router owner interval")
            finalized = (child, interval, self._snapshot(shard))

        self.path.mkdir(parents=True, exist_ok=False)
        with (self.path / "payload.bin").open("xb") as stream:

            def write_value(value: tuple[dict[str, Any], bytes]) -> dict[str, Any]:
                header, data = value
                offset = stream.tell()
                stream.write(data)
                return {**header, "offset": offset, "nbytes": len(data)}

            raw = [
                {"pack": pack, "pack_sha256": digest, **write_value(value)}
                for pack, (digest, value) in enumerate(zip(self.pack_digests, self.raw_gradients, strict=True))
            ]
            pre_reduce = write_value(self.pre_reduce)
            post_reduce: dict[str, Any] = {"owned": False}
            if finalized is not None:
                child, interval, value = finalized
                post_reduce = {"owned": True, "child": child, "range": interval, **write_value(value)}
            payload_bytes = stream.tell()
        manifest = self.path / "manifest.json"
        with manifest.open("x", encoding="utf-8") as stream:
            json.dump(
                {
                    "schema_version": 1,
                    **self.identity,
                    "rollout_id": 3,
                    "step_id": 0,
                    "router": _ROUTER,
                    "expected_packs": self.expected_packs,
                    "byte_order": sys.byteorder,
                    "payload": "payload.bin",
                    "payload_bytes": payload_bytes,
                    "raw_microbatch_gradients": raw,
                    "local_pre_reduce_main_grad": pre_reduce,
                    "finalized_owned_pre_adam_grad": post_reduce,
                },
                stream,
                indent=2,
            )
            stream.write("\n")
        return {
            "manifest": str(manifest),
            "tp_rank": self.identity["tp_rank"],
            "raw_count": len(raw),
            "owned": post_reduce["owned"],
            "payload_bytes": payload_bytes,
        }


class _ForwardBackwardProbe:
    """Scope optional instrumentation to one native training schedule call."""

    def __init__(
        self,
        scheduler: Any,
        rollout_id: int,
        *,
        aten_enabled: bool,
        disable_uninitialized_fill: bool = False,
        router_trace: _RouterGradientTrace | None = None,
        input_trace_cleanup: ExitStack | None = None,
    ) -> None:
        import torch

        from relax.backends.megatron import model as model_backend

        self.rollout_id = rollout_id
        self.cleanup = ExitStack()
        self.before: dict[str, bool] | None = None
        self.during: dict[str, bool] | None = None
        self.after: dict[str, bool] | None = None
        self.disable_uninitialized_fill = disable_uninitialized_fill
        self.fill_uninitialized_memory: dict[str, bool] = {}
        original = model_backend.get_forward_backward_func
        setattr(scheduler, _SCHEDULE_PENDING, self)
        self.cleanup.callback(delattr, scheduler, _SCHEDULE_PENDING)
        if input_trace_cleanup is not None:
            self.cleanup.callback(input_trace_cleanup.close)
        factory_cleanup = self.cleanup.enter_context(ExitStack())
        factory_cleanup.callback(setattr, model_backend, "get_forward_backward_func", original)

        def mode() -> dict[str, bool]:
            return {
                "enabled": torch.are_deterministic_algorithms_enabled(),
                "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
            }

        @wraps(original)
        def get_schedule(*args: Any, **kwargs: Any) -> Callable[..., Any]:
            factory_cleanup.close()
            try:
                schedule = original(*args, **kwargs)
            except BaseException:
                self.cleanup.close()
                raise

            @wraps(schedule)
            def run(*args: Any, **kwargs: Any) -> Any:
                if kwargs.get("forward_only") is not False:
                    self.cleanup.close()
                    raise RuntimeError("Qwen4 diagnostic expected a forward/backward training schedule")
                try:
                    with ExitStack() as settings:
                        if router_trace is not None:
                            router_cleanup = settings.enter_context(ExitStack())
                            if input_trace_cleanup is not None:
                                # An input trace may close itself on forward failure.
                                input_trace_cleanup.callback(router_cleanup.close)
                            router_trace.install(router_cleanup, kwargs["num_microbatches"])
                        if aten_enabled:
                            self.before = mode()
                            settings.callback(
                                torch.use_deterministic_algorithms,
                                self.before["enabled"],
                                warn_only=self.before["warn_only"],
                            )
                            torch.use_deterministic_algorithms(True, warn_only=False)
                            if disable_uninitialized_fill:
                                deterministic = torch.utils.deterministic
                                original_fill = deterministic.fill_uninitialized_memory
                                self.fill_uninitialized_memory["before"] = original_fill
                                settings.callback(setattr, deterministic, "fill_uninitialized_memory", original_fill)
                                deterministic.fill_uninitialized_memory = False
                                self.fill_uninitialized_memory["during"] = deterministic.fill_uninitialized_memory
                            self.during = mode()
                        return schedule(*args, **kwargs)
                finally:
                    if aten_enabled:
                        self.after = mode()
                        if disable_uninitialized_fill:
                            self.fill_uninitialized_memory["after"] = (
                                torch.utils.deterministic.fill_uninitialized_memory
                            )
                    self.cleanup.close()

            return run

        model_backend.get_forward_backward_func = get_schedule

    def receipt(self) -> dict[str, Any]:
        if self.during != {"enabled": True, "warn_only": False} or self.before != self.after:
            raise RuntimeError("ATen strict mode was not verified around the native training schedule")
        receipt = {
            "scope": "aten_forward_backward_and_grad_finalization_only",
            "custom_kernels_determinism_guaranteed": False,
            "before": self.before,
            "during": self.during,
            "after": self.after,
        }
        if self.disable_uninitialized_fill:
            fill = self.fill_uninitialized_memory
            if fill.get("during") is not False or fill.get("before") != fill.get("after"):
                raise RuntimeError("ATen uninitialized-memory fill setting was not restored around the schedule")
            receipt["fill_uninitialized_memory"] = fill.copy()
        return receipt


class _QSADenseCounter:
    def __init__(self, model: list[Any]) -> None:
        import torch
        from megatron.core.transformer.experimental_attention_variant.qsa import QSACoreAttention

        layers = {
            id(module): module.layer_number
            for chunk in model
            for module in chunk.modules()
            if isinstance(module, QSACoreAttention)
        }
        if not layers:
            raise RuntimeError("Qwen4 QSA counting found no QSACoreAttention instances")

        self.instance_count = len(layers)
        self.by_layer = {layer: {"grad_enabled": 0, "grad_disabled": 0} for layer in sorted(set(layers.values()))}
        self.cleanup = ExitStack()
        original = QSACoreAttention._all_selected_cp_forward

        @wraps(original)
        def count(
            module: QSACoreAttention, query: "Tensor", key: "Tensor", value: "Tensor", packed_seq_params: Any
        ) -> "Tensor":
            output = original(module, query, key, value, packed_seq_params)
            layer = layers.get(id(module))
            if layer is not None and packed_seq_params is not None and packed_seq_params.qkv_format == "thd":
                grad_mode = "grad_enabled" if torch.is_grad_enabled() else "grad_disabled"
                self.by_layer[layer][grad_mode] += 1
            return output

        self.cleanup.callback(setattr, QSACoreAttention, "_all_selected_cp_forward", original)
        QSACoreAttention._all_selected_cp_forward = count

    def receipt(self) -> dict[str, Any]:
        return {
            "instance_count": self.instance_count,
            "may_include_activation_recompute": True,
            "by_layer": self.by_layer,
        }


def _sample(tensor: "Tensor") -> "Tensor":
    tensor = tensor.detach()
    if tensor.is_contiguous():
        stride = tensor.numel() // 1024 + 1
        tensor = tensor.view(-1)[::stride][:1024]
    else:
        tensor = tensor[tuple(slice(0, min(4, size)) for size in tensor.shape)]
    return tensor.float().cpu().clone()


def _summarize(values: list[dict[str, Any]], rollout_id: int) -> list[str]:
    errors = [error for value in values for error in value["errors"]]
    if not any(value["table_count"] for value in values):
        errors.append("No loaded, frozen PLE table found across the training ranks")
    samples = [sample for value in values for sample in value["mtp_samples"]]
    for category in _MTP_TARGETS:
        category_samples = [sample for sample in samples if sample["category"] == category]
        if not category_samples:
            errors.append(f"No trainable MTP {category} parameter found")
        elif not any(sample["grad_max"] > 0 for sample in category_samples):
            errors.append(f"No nonzero sampled gradient for MTP {category}")
    if any(sample["lr"] != 0.0 for sample in samples) and not any(sample["delta_max"] > 0 for sample in samples):
        errors.append(f"No sampled MTP weight changed at nonzero LR in rollout {rollout_id}")
    return errors


def _save_roundtrip_checkpoint(
    directory: str,
    args: Namespace,
    model: list[Any],
    optimizer: Any,
    scheduler: Any,
) -> None:
    import torch.distributed as dist

    from relax.backends.megatron.checkpoint_metadata import _collective_checkpoint_probe, validate_native_checkpoint
    from relax.backends.megatron.model import save
    from relax.utils.distributed_utils import get_gloo_group
    from relax.utils.logging_utils import get_logger

    def preflight() -> Path:
        if scheduler.num_steps != 1536:
            raise ValueError("Qwen4 SFT roundtrip requires the restored 1536-sample prefix")
        if args.async_save or args.no_save_optim or args.no_save_rng or args.ckpt_format != "torch_dist":
            raise ValueError("Qwen4 SFT roundtrip requires synchronous torch_dist save with optimizer and RNG state")
        path = Path(directory)
        if not path.is_absolute() or path.is_symlink():
            raise ValueError(f"Qwen4 SFT roundtrip requires an absolute, unused directory: {path}")
        target = path.resolve()
        for checkpoint in (args.load, args.save):
            if checkpoint:
                root = Path(checkpoint).resolve()
                if target.is_relative_to(root) or root.is_relative_to(target):
                    raise ValueError(f"Roundtrip target overlaps a training checkpoint: {root}")
        if target.exists():
            raise FileExistsError(f"Roundtrip target already exists: {target}")
        if not target.parent.is_dir():
            raise FileNotFoundError(f"Roundtrip target parent must already exist: {target.parent}")
        return target

    target = _collective_checkpoint_probe(preflight)
    group = get_gloo_group()
    rank = dist.get_rank(group=group)

    def reserve() -> None:
        if rank == 0:
            # Reserve exclusively after all ranks have checked their view.
            target.mkdir()

    def check_reservation() -> None:
        if not target.is_dir() or any(target.iterdir()):
            raise RuntimeError(f"Roundtrip target is not a shared empty directory: {target}")

    _collective_checkpoint_probe(reserve)
    _collective_checkpoint_probe(check_reservation)

    original_save = args.save
    args.save = str(target)
    try:
        save(iteration=2, model=model, optimizer=optimizer, opt_param_scheduler=scheduler)
    finally:
        args.save = original_save

    dist.barrier(group=group)

    def check_commit() -> None:
        tracker = target / "latest_checkpointed_iteration.txt"
        if tracker.read_text(encoding="utf-8").strip() != "2":
            raise RuntimeError(f"Roundtrip checkpoint tracker did not commit iteration 2: {tracker}")
        checkpoint = target / "iter_0000002"
        # Native formats can embed common state in DCP instead of common.pt.
        validate_native_checkpoint(checkpoint)

    _collective_checkpoint_probe(check_commit)
    if rank == 0:
        receipt = {"directory": str(target), "iteration": 2, "rollout_id": 3, "optimizer_samples": scheduler.num_steps}
        get_logger(__name__).info("QWEN4_SFT_GATE_ROUNDTRIP %s", json.dumps(receipt, sort_keys=True))


def before_train_step(
    args: Namespace,
    rollout_id: int,
    step_id: int,
    model: list[Any],
    optimizer: Any,
    scheduler: Any,
) -> None:
    """Use with QWEN4_SFT_GATE_AUDIT_ROLLOUTS=0,1,2 (zero-based rollout
    IDs)."""
    pending_probe = getattr(scheduler, _SCHEDULE_PENDING, None)
    if pending_probe is not None:
        pending_probe.cleanup.close()
    previous = getattr(scheduler, _PENDING, None)
    if previous is not None:
        previous_rollout, original_schedule_step, original_optimizer_step, previous_trace, previous_counter = previous
        scheduler.step = original_schedule_step
        optimizer.step = original_optimizer_step
        delattr(scheduler, _PENDING)
        if previous_trace is not None:
            previous_trace.cleanup.close()
        if previous_counter is not None:
            previous_counter.cleanup.close()
        raise RuntimeError(f"Qwen4 SFT gate rollout {previous_rollout} did not reach a successful optimizer update")
    if pending_probe is not None:
        raise RuntimeError(
            f"Qwen4 diagnostic rollout {pending_probe.rollout_id} did not complete its training schedule"
        )

    aten_enabled = os.environ.get(_ATEN_ENV) == "1"
    disable_uninitialized_fill = os.environ.get(_DISABLE_UNINITIALIZED_FILL_ENV) == "1"
    if disable_uninitialized_fill and not aten_enabled:
        raise ValueError(f"{_DISABLE_UNINITIALIZED_FILL_ENV} requires {_ATEN_ENV}=1")
    if aten_enabled:
        if args.deterministic_mode:
            raise ValueError(f"{_ATEN_ENV} requires Megatron deterministic_mode=False")
        if args.fully_async and args.use_dynamic_batch_size:
            raise ValueError(f"{_ATEN_ENV} requires the native, non-streaming Megatron training schedule")
    if os.environ.get("QWEN4_SFT_GATE_WARM_MOE") == "1" and not getattr(scheduler, _MOE_WARMED, False):
        from scripts.training.sft.qwen4_sft_moe_warmup import warm_moe_permutations

        warm_moe_permutations(args, rollout_id, step_id)
        setattr(scheduler, _MOE_WARMED, True)

    configured_rollouts = {part.strip() for part in os.environ.get("QWEN4_SFT_GATE_AUDIT_ROLLOUTS", "").split(",")}
    roundtrip_dir = os.environ.get(_ROUNDTRIP_ENV)
    trace_dir = os.environ.get(_TRACE_ENV)
    router_dir = os.environ.get(_ROUTER_GRAD_ENV)
    count_qsa = os.environ.get(_COUNT_QSA_ENV) == "1"
    trace_all_inputs = os.environ.get(_TRACE_ALL_INPUTS_ENV) == "1"
    if router_dir:
        if "3" not in configured_rollouts or count_qsa:
            raise ValueError(f"{_ROUTER_GRAD_ENV} requires audit rollout 3 with QSA counting disabled")
        if rollout_id == 3 and (
            step_id != 0
            or args.fully_async
            or args.tensor_model_parallel_size != 4
            or args.pipeline_model_parallel_size != 1
            or args.qkv_format != "thd"
        ):
            raise ValueError(f"{_ROUTER_GRAD_ENV} requires synchronous TP4/PP1/THD rollout 3 step 0")
    if trace_all_inputs:
        if not trace_dir or "3" not in configured_rollouts:
            raise ValueError(
                f"{_TRACE_ALL_INPUTS_ENV} requires {_TRACE_ENV} and rollout 3 in QWEN4_SFT_GATE_AUDIT_ROLLOUTS"
            )
        if count_qsa:
            raise ValueError(f"{_TRACE_ALL_INPUTS_ENV} cannot be combined with {_COUNT_QSA_ENV}")
        if rollout_id == 3 and step_id != 0:
            raise ValueError(f"{_TRACE_ALL_INPUTS_ENV} requires step 0 of rollout 3")
    if count_qsa:
        if "3" not in configured_rollouts or args.save is not None:
            raise ValueError(f"{_COUNT_QSA_ENV} requires rollout 3 in QWEN4_SFT_GATE_AUDIT_ROLLOUTS and no --save")
        if trace_dir or roundtrip_dir:
            raise ValueError(f"{_COUNT_QSA_ENV} cannot be combined with {_TRACE_ENV} or {_ROUNDTRIP_ENV}")
        if rollout_id == 3 and step_id != 0:
            raise ValueError(f"{_COUNT_QSA_ENV} requires step 0 of rollout 3")
    if roundtrip_dir and "3" not in configured_rollouts:
        raise ValueError(f"{_ROUNDTRIP_ENV} requires rollout 3 in QWEN4_SFT_GATE_AUDIT_ROLLOUTS")
    if trace_dir and "3" not in configured_rollouts:
        raise ValueError(f"{_TRACE_ENV} requires rollout 3 in QWEN4_SFT_GATE_AUDIT_ROLLOUTS")
    if str(rollout_id) not in configured_rollouts:
        if aten_enabled:
            _ForwardBackwardProbe(
                scheduler, rollout_id, aten_enabled=True, disable_uninitialized_fill=disable_uninitialized_fill
            )
        return

    import torch
    import torch.distributed as dist

    from relax.utils.distributed_utils import get_gloo_group
    from relax.utils.logging_utils import get_logger

    if not args.enable_mtp_training or args.mtp_num_layers != 1:
        raise ValueError("Qwen4 SFT audit requires one active MTP layer")
    if getattr(args, "overlap_param_gather", False):
        raise ValueError("Qwen4 SFT audit requires completed parameter synchronization after optimizer.step()")
    if args.rollout_batch_size * args.n_samples_per_prompt != args.global_batch_size:
        raise ValueError("Qwen4 SFT audit requires exactly one optimizer update per rollout")
    if scheduler.num_steps != rollout_id * args.global_batch_size:
        raise RuntimeError(f"Unexpected optimizer sample count {scheduler.num_steps} at rollout {rollout_id}")
    if roundtrip_dir and rollout_id == 3 and step_id == 0:
        _save_roundtrip_checkpoint(roundtrip_dir, args, model, optimizer, scheduler)

    errors = []
    tables = []
    targets = {}
    optimizer_params = {id(param) for group in optimizer.param_groups for param in group["params"]}
    for chunk in model:
        for name, module in chunk.named_modules():
            if name.endswith(_TABLE):
                weight = module._buffers.get("weight")
                if (
                    weight is None
                    or weight.requires_grad
                    or weight.device.type != "cpu"
                    or not weight.is_pinned()
                    or not getattr(module, "_table_loaded", False)
                    or id(weight) in optimizer_params
                ):
                    errors.append(f"Expected a loaded, pinned and non-optimizer PLE buffer at {name}")
                else:
                    tables.append((name, weight, _sample(weight)))
        for name, param in chunk.named_parameters():
            if ".mtp." not in name or not param.requires_grad or not param.numel():
                continue
            for category, patterns in _MTP_TARGETS.items():
                if category not in targets and any(pattern in name for pattern in patterns):
                    targets[category] = (name, param, _sample(param))
                    break

    trace = None
    tracing = bool(trace_dir and rollout_id == 3 and step_id == 0)
    if tracing:
        try:
            if args.fully_async or args.pipeline_model_parallel_size != 1 or args.qkv_format != "thd":
                raise ValueError("Qwen4 trace requires synchronous PP1 packed THD training")
            trace = _StepTrace(
                trace_dir, dist.get_rank(group=get_gloo_group()), model, optimizer, errors, trace_all_inputs
            )
            trace.install()
        except Exception as exc:
            if trace is not None:
                trace.cleanup.close()
            trace = None
            errors.append(f"Qwen4 trace setup: {exc}")

    qsa_counter = _QSADenseCounter(model) if count_qsa and rollout_id == 3 else None
    tracing_router = bool(router_dir and rollout_id == 3)
    router_trace = None
    if tracing_router:
        try:
            router_trace = _RouterGradientTrace(router_dir, dist.get_rank(group=get_gloo_group()), model, optimizer)
        except Exception as exc:
            errors.append(f"Qwen4 router gradient trace setup: {exc}")
    probe = None
    if aten_enabled or router_trace is not None:
        probe = _ForwardBackwardProbe(
            scheduler,
            rollout_id,
            aten_enabled=aten_enabled,
            disable_uninitialized_fill=disable_uninitialized_fill,
            router_trace=router_trace,
            input_trace_cleanup=trace.cleanup if trace is not None and router_trace is not None else None,
        )
    original_schedule_step = scheduler.step
    original_optimizer_step = optimizer.step
    setattr(scheduler, _PENDING, (rollout_id, original_schedule_step, original_optimizer_step, trace, qsa_counter))
    gradients = {}
    router_receipt = None

    def capture_gradients() -> Any:
        nonlocal router_receipt
        optimizer.step = original_optimizer_step
        if qsa_counter is not None:
            qsa_counter.cleanup.close()
        if trace is not None:
            try:
                trace.before_adam()
            except Exception as exc:
                errors.append(f"Qwen4 trace finalized router gradient: {exc}")
        if router_trace is not None:
            try:
                router_receipt = router_trace.write()
            except Exception as exc:
                errors.append(f"Qwen4 router gradient trace report: {exc}")
        for category, (_, parameter, _) in targets.items():
            grad = getattr(parameter, "main_grad", None)
            if grad is None:
                grad = parameter.grad
            gradients[category] = float(_sample(grad).abs().max()) if grad is not None else 0.0
        return original_optimizer_step()

    def after_update(increment: int) -> None:
        scheduler.step = original_schedule_step
        delattr(scheduler, _PENDING)
        local_groups = [group for group in optimizer.param_groups if group["params"]]
        lr_before = sorted({float(group["lr"]) for group in local_groups})
        wd_before = sorted({float(group["weight_decay"]) for group in local_groups})
        original_schedule_step(increment)
        if increment != args.global_batch_size or scheduler.num_steps != (rollout_id + 1) * args.global_batch_size:
            errors.append(f"Unexpected optimizer sample count {scheduler.num_steps} after rollout {rollout_id}")
        for name, table, initial in tables:
            if table.grad is not None or not torch.equal(_sample(table), initial):
                errors.append(f"Frozen PLE buffer acquired a gradient or its sampled weights changed: {name}")

        mtp_samples = []
        for category, (name, parameter, initial) in targets.items():
            grad_max = gradients.get(category, 0.0)
            delta_max = float((_sample(parameter) - initial).abs().max())
            if not math.isfinite(grad_max) or not math.isfinite(delta_max):
                errors.append(f"Nonfinite MTP gradient or parameter change: {name}")
            mtp_samples.append(
                {
                    "category": category,
                    "name": name,
                    "grad_max": grad_max,
                    "delta_max": delta_max,
                    "lr": max(lr_before, default=0.0),
                }
            )

        group = get_gloo_group()
        rank = dist.get_rank(group=group)
        trace_receipt = None
        if trace is not None:
            try:
                trace_receipt = trace.write(scheduler.num_steps)
            except Exception as exc:
                errors.append(f"Qwen4 trace report: {exc}")
        aten_receipt = None
        if aten_enabled:
            try:
                aten_receipt = probe.receipt()
            except RuntimeError as exc:
                errors.append(f"Qwen4 ATen strict report: {exc}")
        states = [None] * dist.get_world_size(group=group)
        dist.all_gather_object(
            states,
            {
                "rank": rank,
                "table_count": len(tables),
                "mtp_samples": mtp_samples,
                "lr_used": lr_before,
                "wd_used": wd_before,
                "errors": errors,
                **({"trace": trace_receipt} if tracing else {}),
                **({"qsa_dense_thd_calls": qsa_counter.receipt()} if qsa_counter is not None else {}),
                **({"aten_deterministic": aten_receipt} if aten_enabled else {}),
                **({"router_gradient_trace": router_receipt} if tracing_router else {}),
            },
            group=group,
        )
        failures = _summarize(states, rollout_id)
        if tracing and not any((state["trace"] or {}).get("router_grad_owned") for state in states):
            failures.append("Qwen4 trace found no finalized router gradient owner across training ranks")
        if tracing_router:
            receipts = [
                state["router_gradient_trace"] for state in states if state["router_gradient_trace"] is not None
            ]
            if len(receipts) != len(states) or sorted(r["tp_rank"] for r in receipts if r["owned"]) != [0, 1, 2, 3]:
                failures.append("Qwen4 router gradient trace requires one finalized owner for each TP rank")
        if failures:
            raise RuntimeError(f"Qwen4 SFT gate rollout {rollout_id} failed: {'; '.join(dict.fromkeys(failures))}")
        if rank == 0:
            receipt = {
                "rollout_id": rollout_id,
                "step_id": step_id,
                "optimizer_samples": scheduler.num_steps,
                "lr_warmup_samples": scheduler.lr_warmup_steps,
                "lr_decay_samples": scheduler.lr_decay_steps,
                "weight_decay_samples": scheduler.wd_incr_steps,
                "ranks": states,
            }
            get_logger(__name__).info("QWEN4_SFT_GATE_AUDIT %s", json.dumps(receipt, sort_keys=True))

    # The optimizer can mutate gradients, and Megatron advances the scheduler only on success.
    optimizer.step = capture_gradients
    scheduler.step = after_update
