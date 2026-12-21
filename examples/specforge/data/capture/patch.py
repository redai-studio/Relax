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
"""

import os

import torch

from examples.specforge.data.capture import chunks as capture_chunks
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)

ENV_OUTPUT_DIR = "RELAX_DSPARK_CAPTURE_DIR"
ENV_LAYER_IDS = "RELAX_DSPARK_CAPTURE_LAYER_IDS"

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


def install() -> None:
    """Monkeypatch DeepSeek-V4 forward paths.

    Idempotent, scheduler-process only.
    """
    global _installed
    if _installed:
        return

    from sglang.srt.distributed import get_tp_group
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
        from examples.specforge.data.capture.config import DSV4_MAX_PREFILL_TOKENS

        if forward_batch.forward_mode.is_extend() and input_ids.numel() > DSV4_MAX_PREFILL_TOKENS:
            raise RuntimeError("DSv4 capture forward exceeds 65535 query tokens; check capture server budgets")
        result = original_inner_forward(self, input_ids, positions, forward_batch, *args, **kwargs)
        try:
            if forward_batch.forward_mode.is_extend() and get_tp_group().rank_in_group == 0:
                if not (isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], list)):
                    raise RuntimeError("DSpark capture was not enabled on the target model")
                (hidden, _pre_hc_head), aux = result
                write_capture_chunks(hidden, aux, forward_batch, output_dir, layer_ids, "deepseek_v4")
        except Exception as e:  # capture must never break the forward pass
            for rid in getattr(forward_batch, "rids", None) or []:
                if rid.startswith(capture_chunks.RID_PREFIX):
                    capture_chunks.mark_error(output_dir, rid, str(e))
            logger.warning(f"DSpark capture stash failed: {e}")
        return result

    outer_cls.forward = patched_outer_forward
    inner_cls.forward = patched_inner_forward
    _installed = True
    logger.info(f"DSpark capture patch installed (dir={output_dir}, layers={layer_ids})")


def _host_lengths(forward_batch, name: str):
    values = getattr(forward_batch, f"{name}_cpu", None)
    if values is None:
        values = getattr(forward_batch, name, None)
        if values is None:
            raise RuntimeError(f"offline chunk capture requires explicit {name}")
        return values.tolist()
    return values


def write_capture_chunks(
    hidden_states, aux_list, forward_batch, output_dir: str, layer_ids: list[int], model_type: str
) -> None:
    rids = getattr(forward_batch, "rids", None)
    if not rids or not any(rid.startswith(capture_chunks.RID_PREFIX) for rid in rids):
        return

    # SGLang 1.0 packs K3's TP-only captures along the feature dimension.
    packed = isinstance(aux_list, torch.Tensor)
    if packed:
        if aux_list.shape != (hidden_states.shape[0], hidden_states.shape[1] * len(layer_ids)):
            raise RuntimeError("packed DFlash capture shape disagrees with the requested layers")
    elif len(aux_list) != len(layer_ids):
        raise RuntimeError(f"expected {len(layer_ids)} captured aux layers, got {len(aux_list)}")

    seq_lens = _host_lengths(forward_batch, "extend_seq_lens")
    prefix_lens = _host_lengths(forward_batch, "extend_prefix_lens")
    if not (len(rids) == len(seq_lens) == len(prefix_lens)):
        raise RuntimeError("capture batch metadata length mismatch")
    if hidden_states.shape[0] != sum(seq_lens) or (
        not packed and any(t.shape[0] != hidden_states.shape[0] for t in aux_list)
    ):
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
                if packed:
                    aux = aux_list[row_start:row_end].detach().to(device="cpu", dtype=torch.bfloat16, copy=True)
                else:
                    aux = torch.cat(
                        [
                            tensor[row_start:row_end].detach().to(device="cpu", dtype=torch.bfloat16)
                            for tensor in aux_list
                        ],
                        dim=-1,
                    )
                payload = {
                    "hidden_states": aux.unsqueeze(0),
                    "target_last_hidden_states": hidden_states[row_start:row_end]
                    .detach()
                    .to(device="cpu", dtype=torch.bfloat16)
                    .clone()
                    .unsqueeze(0),
                }
                capture_chunks.write_chunk(output_dir, rid, source_start, payload)
        offset = end


def run_scheduler_process_with_capture(*args, **kwargs):
    """Drop-in for `Engine.run_scheduler_process_func`: install, then delegate.

    Relax's SGLang patch exposes `run_scheduler_process_func` as an overridable
    `Engine` class attribute (`srt/entrypoints/engine.py:215`), which is the
    same seam `relax/backends/sglang/sglang_engine.py:76-89` uses for its own
    scheduler-process patches.
    """
    model_type = os.environ.get("RELAX_SPECFORGE_CAPTURE_MODEL_TYPE", "deepseek_v4")
    if model_type in ("qwen3_5", "qwen3_5_moe", "kimi_k3"):
        from examples.specforge.data.capture.dflash_patch import install as install_dflash

        install_dflash(model_type)
    elif model_type == "deepseek_v4":
        install()
    else:
        raise ValueError(f"unsupported offline capture model type: {model_type}")
    from sglang.srt.managers.scheduler import run_scheduler_process

    return run_scheduler_process(*args, **kwargs)
