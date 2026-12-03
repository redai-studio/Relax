# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""DSpark feature capture patch, applied inside the SGLang scheduler process.

Why this exists (see the design doc's offline-capture section): SpecForge's own
offline capture backend (`specforge/offline_capture/sglang_backend/`) is a
~940-line fork of SGLang's `ModelRunner` internals pinned to 0.5.14, and
upstream never exercised it for DeepSeek-V4 — every DSv4 recipe in SpecForge
uses the *online* capture server instead. Rather than chase that fork forward
(0.5.17 moved `tp_rank`/`tp_size` into a `ParallelState` object), this module
captures the two tensors DSpark needs directly from the model, using only
API surface that 0.5.17 already provides:

- `DeepseekV4ForCausalLM.set_dspark_layers_to_capture(layer_ids)`
  (`srt/models/deepseek_v4.py:2545-2553`) turns on per-layer aux capture.
  Upstream only calls it when a DSpark draft worker exists — there is no
  server arg for it (`model_runner.py` carries a literal
  "TODO: expose this to server args?") — so we set it ourselves.
- With capture on, the inner `DeepseekV4Model.forward` returns
  `(post-norm hidden_states, pre_hc_head), dspark_aux_hidden_states`
  (`:2461-2467`), where each aux entry is already the mHC-aware
  `completed.mean(dim=1)` of that layer (`:2433-2440`). Both tensors we need
  are therefore available from one forward; only the outer forward's
  `logits_processor` call collapses them to one, which is why the hook sits on
  the inner model.

Offline requests register their full token length and retained training ranges
in `capture_chunks` before submission. The hook intersects each forward chunk
with those ranges before the accelerator-to-CPU copy, using prefix lengths as
absolute token offsets. The driver joins the compact intervals only after
complete retained-range coverage, then publishes one standard SpecForge record.
Model KV and compression state stay inside the same SGLang request across all
chunks.

Unregistered online requests retain the legacy `.pt` / `.skipped` protocol.
Their whole-prompt check uses `orig_seq_lens`, because `seq_lens` describes the
current chunk end. Capture I/O errors are recorded for the offline driver and
logged without breaking the model forward. An oversized prefill is rejected
before entering the uint16-indexed DSv4 kernel.
"""

import os

import torch

from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)

ENV_OUTPUT_DIR = "RELAX_DSPARK_CAPTURE_DIR"
ENV_LAYER_IDS = "RELAX_DSPARK_CAPTURE_LAYER_IDS"

# Suffixes the driver polls for. `.skipped` is as much a result as `.pt`: it is
# how the driver learns a request will never produce a feature.
CAPTURE_SUFFIX = ".pt"
SKIPPED_SUFFIX = ".skipped"

_installed = False


def _capture_dir() -> str:
    path = os.environ.get(ENV_OUTPUT_DIR)
    if not path:
        raise RuntimeError(f"{ENV_OUTPUT_DIR} must be set in the scheduler process environment")
    return path


def _layer_ids() -> list:
    raw = os.environ.get(ENV_LAYER_IDS)
    if not raw:
        raise RuntimeError(f"{ENV_LAYER_IDS} must be set (e.g. '40,41,42')")
    return [int(x) for x in raw.split(",") if x.strip()]


def capture_path(output_dir: str, rid: str) -> str:
    return os.path.join(output_dir, f"{rid}{CAPTURE_SUFFIX}")


def skipped_path(output_dir: str, rid: str) -> str:
    return os.path.join(output_dir, f"{rid}{SKIPPED_SUFFIX}")


def install() -> None:
    """Monkeypatch DeepSeek-V4 forward paths.

    Idempotent, scheduler-process only.
    """
    global _installed
    if _installed:
        return

    from sglang.srt.models import deepseek_v4

    outer_cls = deepseek_v4.DeepseekV4ForCausalLM
    inner_cls = deepseek_v4.DeepseekV4Model
    original_outer_forward = outer_cls.forward
    original_inner_forward = inner_cls.forward
    layer_ids = _layer_ids()
    output_dir = _capture_dir()
    os.makedirs(output_dir, exist_ok=True)

    def patched_outer_forward(self, *args, **kwargs):
        # Enable capture before delegating: the inner forward reads
        # `dspark_layers_to_capture` at its very start, and the outer forward's
        # own unpacking branches on `capture_aux_hidden_states`.
        if getattr(self.model, "dspark_layers_to_capture", None) is None:
            self.set_dspark_layers_to_capture(layer_ids)
            logger.info(f"DSpark capture enabled for layers {layer_ids}")
        return original_outer_forward(self, *args, **kwargs)

    def patched_inner_forward(self, input_ids, positions, forward_batch, *args, **kwargs):
        from relax.backends.specforge.data.capture.config import DSV4_MAX_PREFILL_TOKENS

        if forward_batch.forward_mode.is_extend() and input_ids.numel() > DSV4_MAX_PREFILL_TOKENS:
            raise RuntimeError("DSv4 capture forward exceeds 65535 query tokens; check capture server budgets")
        result = original_inner_forward(self, input_ids, positions, forward_batch, *args, **kwargs)
        try:
            _maybe_stash(result, forward_batch, output_dir, len(layer_ids), layer_ids=layer_ids)
        except Exception as e:  # capture must never break the forward pass
            from relax.backends.specforge.data.capture import chunks as capture_chunks

            for rid in getattr(forward_batch, "rids", None) or []:
                if rid.startswith(capture_chunks.RID_PREFIX):
                    capture_chunks.mark_error(output_dir, rid, str(e))
            logger.warning(f"DSpark capture stash failed: {e}")
        return result

    outer_cls.forward = patched_outer_forward
    inner_cls.forward = patched_inner_forward
    _installed = True
    logger.info(f"DSpark capture patch installed (dir={output_dir}, layers={layer_ids})")


def _maybe_stash(
    result,
    forward_batch,
    output_dir: str,
    num_layers: int,
    *,
    layer_ids: list | None = None,
    model_type: str = "deepseek_v4",
) -> None:
    # Only extend forwards carry a full token sequence; decode forwards hold one
    # token per request and would overwrite good captures with single rows.
    if not forward_batch.forward_mode.is_extend():
        return
    # Capture-on shape is ((hidden_states, pre_hc_head), aux_list).
    if not (isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], list)):
        return

    from sglang.srt.distributed import get_tensor_model_parallel_rank

    if get_tensor_model_parallel_rank() != 0:
        return

    (hidden_states, _pre_hc_head), aux_list = result
    if len(aux_list) != num_layers:
        raise RuntimeError(f"expected {num_layers} captured aux layers, got {len(aux_list)}")

    from relax.backends.specforge.data.capture.batching import extend_lengths, slice_batch

    seq_lens, prefix_lens, total_seq_lens = extend_lengths(forward_batch)
    from relax.backends.specforge.data.capture import chunks as capture_chunks

    rids = getattr(forward_batch, "rids", None)
    if rids and any(rid.startswith(capture_chunks.RID_PREFIX) for rid in rids):
        if not (len(rids) == len(seq_lens) == len(prefix_lens)):
            raise RuntimeError("capture batch metadata length mismatch")
        if (
            getattr(forward_batch, "extend_prefix_lens_cpu", None) is None
            and getattr(forward_batch, "extend_prefix_lens", None) is None
        ):
            raise RuntimeError("offline chunk capture requires explicit prefix lengths")
        if any(t.shape[0] != sum(seq_lens) for t in [hidden_states, *aux_list]):
            raise RuntimeError("capture metadata disagrees with hidden-state rows")
        original_lengths = getattr(forward_batch, "orig_seq_lens", None)
        if original_lengths is not None:
            if hasattr(original_lengths, "tolist"):
                original_lengths = original_lengths.tolist()
            if len(original_lengths) != len(rids):
                raise RuntimeError("capture original-length metadata mismatch")
        offset = 0
        for request_index, (rid, length, prefix) in enumerate(zip(rids, seq_lens, prefix_lens)):
            end = offset + length
            if rid.startswith(capture_chunks.RID_PREFIX) and length > 0:
                capture_chunks.validate_capture_identity(output_dir, rid, layer_ids, model_type)
                if original_lengths is not None:
                    capture_chunks.validate_original_length(output_dir, rid, original_lengths[request_index])
                for local_start, local_end, source_start in capture_chunks.retained_slices(
                    output_dir, rid, prefix, length
                ):
                    row_start = offset + local_start
                    row_end = offset + local_end
                    payload = {
                        "hidden_states": torch.cat(
                            [
                                tensor[row_start:row_end].detach().to(device="cpu", dtype=torch.bfloat16)
                                for tensor in aux_list
                            ],
                            dim=-1,
                        ).unsqueeze(0),
                        "target_last_hidden_states": hidden_states[row_start:row_end]
                        .detach()
                        .to(device="cpu", dtype=torch.bfloat16)
                        .clone()
                        .unsqueeze(0),
                    }
                    capture_chunks.write_chunk(output_dir, rid, source_start, payload)
            offset = end
        if all(rid.startswith(capture_chunks.RID_PREFIX) for rid in rids):
            return
    # A driver-managed offline target also receives SGLang health probes.
    if os.environ.get("RELAX_SPECFORGE_OFFLINE_CAPTURE") == "1":
        return
    aux = torch.cat([t.to(torch.bfloat16) for t in aux_list], dim=-1)
    last_hidden = hidden_states.to(torch.bfloat16)
    usable, skipped = slice_batch(
        getattr(forward_batch, "rids", None),
        seq_lens,
        prefix_lens,
        total_seq_lens,
        total_tokens=int(aux.shape[0]),
    )

    # Preserve legacy online requests even when co-batched with offline ones.
    skipped = [rid for rid in skipped if not rid.startswith(capture_chunks.RID_PREFIX)]
    usable = [row for row in usable if not row.rid.startswith(capture_chunks.RID_PREFIX)]
    for rid in skipped:
        _write_marker(skipped_path(output_dir, rid))
    for row in usable:
        payload = {
            # [1, seq, hidden_size * num_layers] and [1, seq, hidden_size] — the
            # leading batch dim is what SpecForge's offline normalizer expects.
            "hidden_states": aux[row.start : row.end].detach().unsqueeze(0).cpu().clone(),
            "target_last_hidden_states": last_hidden[row.start : row.end].detach().unsqueeze(0).cpu().clone(),
        }
        _write_atomic(capture_path(output_dir, row.rid), payload)
    if skipped:
        # Log the numbers, not just the count: a chunked capture is otherwise
        # very hard to attribute (the first chunk looks like a short prefill).
        logger.warning(
            f"DSpark capture skipped {len(skipped)} requests not covered by a single forward "
            f"(extend={seq_lens} prefix={prefix_lens} total={total_seq_lens}): {skipped[:4]}"
        )


def _write_atomic(path: str, payload: dict) -> None:
    """Publish with a single rename so a polling driver never sees a partial
    file."""
    tmp_path = f"{path}.tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def _write_marker(path: str) -> None:
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w"):
        pass
    os.replace(tmp_path, path)


def run_scheduler_process_with_capture(*args, **kwargs):
    """Drop-in for `Engine.run_scheduler_process_func`: install, then delegate.

    Relax's SGLang patch exposes `run_scheduler_process_func` as an overridable
    `Engine` class attribute (`srt/entrypoints/engine.py:215`), which is the
    same seam `relax/backends/sglang/sglang_engine.py:76-89` uses for its own
    scheduler-process patches.
    """
    model_type = os.environ.get("RELAX_SPECFORGE_CAPTURE_MODEL_TYPE", "deepseek_v4")
    if model_type in ("qwen3_5", "qwen3_5_moe"):
        from relax.backends.specforge.data.capture.dflash_patch import install as install_dflash

        install_dflash(model_type)
    elif model_type == "deepseek_v4":
        install()
    else:
        raise ValueError(f"unsupported offline capture model type: {model_type}")
    from sglang.srt.managers.scheduler import run_scheduler_process

    return run_scheduler_process(*args, **kwargs)
