# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Opt-in document packing, retaining existing QSA/GDN kernels and CP
boundaries.

Tokenwise layers, MoE, FSDP boundaries and chunked projections run once per
pack. AscendC GDN and grouped QSA use document boundaries inside a single
packed call. Other backends retain per-document execution. No upstream chunk-
loss implementation is replaced.
"""

import inspect
from contextvars import ContextVar
from functools import wraps
from types import MethodType

import torch
import torch.nn.functional as F

from .packed_sft import document_weighted_mean


_decoder_layout = ContextVar("relax_sft_document_layout", default=None)


def _bind(module, implementation, attribute="forward"):
    original = getattr(module, attribute)
    signature = inspect.signature(original)

    @wraps(original)
    def forward(self, *args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        positional, named = [], {}
        has_varargs = any(
            parameter.kind == inspect.Parameter.VAR_POSITIONAL and bound.arguments.get(name)
            for name, parameter in signature.parameters.items()
        )
        for name, value in bound.arguments.items():
            kind = signature.parameters[name].kind
            if kind == inspect.Parameter.VAR_KEYWORD:
                named.update(value)
            elif kind == inspect.Parameter.VAR_POSITIONAL:
                positional.extend(value)
            elif kind == inspect.Parameter.POSITIONAL_ONLY or (
                has_varargs and kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
            ):
                positional.append(value)
            else:
                named[name] = value
        return implementation(self, original, *positional, **named)

    # ``original`` is already bound. MethodType will strip one parameter from
    # the wrapper signature, so retain an explicit self for recompute's bind().
    forward.__signature__ = signature.replace(
        parameters=[
            inspect.Parameter("_packing_self", inspect.Parameter.POSITIONAL_ONLY),
            *signature.parameters.values(),
        ]
    )
    setattr(module, attribute, MethodType(forward, module))


def _document_kwargs(kwargs, layout, index):
    result = {k: v for k, v in kwargs.items() if not k.startswith("sft_")}
    for key in ("position_ids", "cache_position"):
        value = result.get(key)
        if isinstance(value, torch.Tensor) and value.shape[-1] == layout.local_offsets[-1]:
            result[key] = value[..., layout.local_offsets[index] : layout.local_offsets[index + 1]]
    # Each original CP adapter sees exactly one full document, as in MBS1.
    for key in ("cu_seqlens", "cu_seq_lens_q", "cu_seq_lens_k"):
        result.pop(key, None)
    result["cp_sequence_length"] = layout.lengths[index]
    return result


def _decoder_forward(self, original, hidden_states, *args, **kwargs):
    layout = kwargs.get("sft_packing_layout")
    if layout is None:
        return original(hidden_states, *args, **kwargs)
    token = _decoder_layout.set(layout)
    try:
        # The layout is also an explicit checkpoint argument: recomputation
        # restores the context rather than relying on a stale global variable.
        return original(hidden_states, *args, **kwargs)
    finally:
        _decoder_layout.reset(token)


def _ple_forward(self, original, hidden_states, input_ids, past_key_values=None, conv_mask=None, **kwargs):
    # Transformers 5.26 calls the third PLE argument cache.
    cache = kwargs.pop("cache", past_key_values)
    layout = _decoder_layout.get()
    if layout is None:
        return original(hidden_states, input_ids, cache, conv_mask=conv_mask, **kwargs)
    outputs = []
    for index, (a, b) in enumerate(zip(layout.local_offsets[:-1], layout.local_offsets[1:])):
        outputs.append(
            original(
                hidden_states[:, a:b],
                input_ids[:, a:b],
                cache,
                conv_mask=None if conv_mask is None else conv_mask[:, a:b],
                **(_document_kwargs(kwargs, layout, index) if kwargs else {}),
            )
        )
    return torch.cat(outputs, dim=1)


def _gdn_forward(self, original, hidden_states, cache_params=None, attention_mask=None, **kwargs):
    layout = kwargs.get("sft_packing_layout")
    if layout is None:
        return original(hidden_states, cache_params=cache_params, attention_mask=attention_mask, **kwargs)
    if getattr(self, "_relax_varlen", False) and cache_params is None and kwargs.get("cache") is None:
        from .performance_ops.packed_attention import packed_gdn

        return packed_gdn(self, hidden_states, attention_mask, layout)
    outputs = []
    for index, (a, b) in enumerate(zip(layout.local_offsets[:-1], layout.local_offsets[1:])):
        outputs.append(
            original(
                hidden_states[:, a:b],
                cache_params=cache_params,
                attention_mask=None if attention_mask is None else attention_mask[:, a:b],
                **_document_kwargs(kwargs, layout, index),
            )
        )
    return torch.cat(outputs, dim=1)


def _qsa_forward(self, original, hidden_states, position_embeddings, attention_mask=None, **kwargs):
    layout = kwargs.get("sft_packing_layout")
    if layout is None:
        return original(hidden_states, position_embeddings, attention_mask=attention_mask, **kwargs)
    if getattr(self, "_relax_varlen", False) and kwargs.get("past_key_values") is None and kwargs.get("cache") is None:
        from .model_utils import _ulysses_cp_context
        from .performance_ops.context_parallel import qsa_grouped_forward

        group, _, _ = _ulysses_cp_context()
        return qsa_grouped_forward(
            self, hidden_states, position_embeddings, attention_mask, ulysses_group=group, packed_layout=layout
        )
    outputs = []
    for index, (a, b, length, padded) in enumerate(
        zip(
            layout.local_offsets[:-1],
            layout.local_offsets[1:],
            layout.lengths,
            layout.padded_lengths,
        )
    ):
        if layout.cp_size > 1:
            mask = (torch.arange(padded, device=hidden_states.device) < length).unsqueeze(0)
        else:
            mask = torch.ones((length, length), dtype=torch.bool, device=hidden_states.device).tril()[None, None]
        output, _ = original(
            hidden_states[:, a:b],
            tuple(value[:, a:b] for value in position_embeddings),
            attention_mask=mask,
            **_document_kwargs(kwargs, layout, index),
        )
        outputs.append(output)
    return torch.cat(outputs, dim=1), None


def _shard_embeddings(embeddings, positions, validity, layout, group):
    if layout.cp_size == 1:
        return embeddings, positions, validity
    from fsdp_turbo.distributed.context_parallel.batch import pad_tensor_to_multiple, shard_fused_sequence_inputs

    local_embeddings, local_positions, local_validity = [], [], []
    multiple = layout.cp_size * layout.compress_ratio
    for emb, pos, valid in zip(
        layout.documents(embeddings),
        layout.documents(positions, -1),
        layout.documents(validity),
    ):
        emb, pos, valid = shard_fused_sequence_inputs(
            inputs_embeds=pad_tensor_to_multiple(emb, multiple, dim=1, pad_value=0),
            position_ids=pad_tensor_to_multiple(pos, multiple, dim=-1, pad_value=0),
            attention_mask=pad_tensor_to_multiple(valid, multiple, dim=1, pad_value=0),
            group=group,
        )
        local_embeddings.append(emb)
        local_positions.append(pos)
        local_validity.append(valid)
    return torch.cat(local_embeddings, 1), torch.cat(local_positions, -1), torch.cat(local_validity, 1)


def _backbone_forward(self, original, input_ids=None, attention_mask=None, **kwargs):
    layout = kwargs.get("sft_packing_layout")
    if layout is None:
        return original(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
    from .model_utils import _ulysses_cp_context

    group, _, _ = _ulysses_cp_context()
    embeddings = self.get_input_embeddings()(input_ids)
    for modality, pixel_key, grid_key in (
        ("image", "pixel_values", "image_grid_thw"),
        ("video", "pixel_values_videos", "video_grid_thw"),
    ):
        pixels, grid = kwargs.pop(pixel_key, None), kwargs.pop(grid_key, None)
        if pixels is None:
            continue
        get_features = self.get_image_features if modality == "image" else self.get_video_features
        features = torch.cat(get_features(pixels, grid, return_dict=True).pooler_output, 0)
        features = features.to(embeddings.device, embeddings.dtype)
        image_mask, video_mask = self.get_placeholder_mask(
            input_ids,
            inputs_embeds=embeddings,
            **{modality + "_features": features},
        )
        embeddings = embeddings.masked_scatter(image_mask if modality == "image" else video_mask, features)
    positions = kwargs.pop("sft_backbone_positions")
    embeddings, positions, validity = _shard_embeddings(embeddings, positions, attention_mask, layout, group)
    for key in ("position_ids", "inputs_embeds", "mm_token_type_ids", "labels", "logits_to_keep"):
        kwargs.pop(key, None)
    return self.language_model(
        input_ids=None,
        inputs_embeds=embeddings,
        position_ids=positions,
        attention_mask={"indexed_attention": None, "full_attention": None, "linear_attention": validity},
        ple_input_ids=layout.shard(input_ids),
        **kwargs,
    )


def _model_forward(self, original, input_ids=None, attention_mask=None, **kwargs):
    layout = kwargs.get("sft_packing_layout")
    if layout is None:
        return original(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
    targets = kwargs.pop("sft_targets")
    temperature = kwargs.pop("sft_temperature", 1.0)
    labels = kwargs.pop("labels", None)
    mtp_mask = kwargs.pop("mtp_loss_mask", None)
    compute_mtp = self.enable_mtp and labels is not None
    self._last_mtp_loss = None
    captured = {}

    def capture(module, inputs, output):
        captured["hidden"] = output if isinstance(output, torch.Tensor) else output[0]

    handle = self.model.language_model.layers[-1].register_forward_hook(capture) if compute_mtp else None
    try:
        output = self.model(input_ids=input_ids, attention_mask=attention_mask, return_dict=True, **kwargs)
    finally:
        if handle is not None:
            handle.remove()
    result = self.lm_head(
        output.last_hidden_state,
        targets=layout.shard(targets, fill=-100),
        chunk_rows=self.sft_chunk_rows,
        model_output_dtype=self.fsdp_original_output_dtype,
        **({"temperature": temperature} if temperature != 1.0 else {}),
    )
    if compute_mtp:
        self._last_mtp_loss = self._compute_mtp_loss(
            captured["hidden"],
            input_ids=input_ids,
            labels=labels,
            mtp_loss_mask=mtp_mask,
            attention_mask=attention_mask,
            **kwargs,
        )
    return result


def _mtp_forward(
    self,
    original,
    hidden_states,
    input_ids=None,
    labels=None,
    mtp_loss_mask=None,
    attention_mask=None,
    embed_tokens=None,
    rotary_emb=None,
    output_layer=None,
    **kwargs,
):
    layout = kwargs.get("sft_packing_layout")
    if layout is None:
        return original(
            hidden_states,
            input_ids=input_ids,
            labels=labels,
            mtp_loss_mask=mtp_loss_mask,
            attention_mask=attention_mask,
            embed_tokens=embed_tokens,
            rotary_emb=rotary_emb,
            output_layer=output_layer,
            **kwargs,
        )
    from .model_utils import _ulysses_cp_context

    group, _, _ = _ulysses_cp_context()
    weights = kwargs["sft_doc_weights"]
    losses = []
    if getattr(self.config, "mtp_detach_backbone", False):
        # Only cut the backbone input. Later depths still train earlier MTP steps.
        hidden_states = hidden_states.detach().requires_grad_(True)
    for depth in range(self.config.mtp_num_layers):
        input_ids = layout.shift(input_ids)
        labels = layout.shift(labels, fill=-100)
        if depth and mtp_loss_mask is not None:
            mtp_loss_mask = layout.shift(mtp_loss_mask, fill=False)
        supervised_labels = labels if mtp_loss_mask is None else labels.masked_fill(~mtp_loss_mask, -100)
        # Preserve the existing SFT call's position_ids=None semantics. Each
        # standalone document reconstructs its MTP position frame from zero.
        positions = []
        for ids in layout.documents(input_ids):
            pos, _, _ = self._prepare_position_ids(None, ids, None, None)
            positions.append(pos)
        full_positions = torch.cat(positions, dim=-1)
        if layout.cp_size > 1 and getattr(self.config, "mtp_local_embedding", True):
            inputs = embed_tokens(layout.shard(input_ids))
            local_positions = layout.shard(full_positions, -1)
            validity = layout.shard(attention_mask)
            inputs = inputs * validity.unsqueeze(-1).to(inputs.dtype)
        elif layout.cp_size > 1:
            from fsdp_turbo.models.qwen.modeling_qwen4_exp import (
                _cal_split_sizes,
                _split_forward_gather_backward,
            )

            embedded = embed_tokens(input_ids)
            parts = []
            for doc, padded in zip(layout.documents(embedded), layout.padded_lengths):
                doc = F.pad(doc, (0, 0, 0, padded - doc.size(1)))
                parts.append(
                    _split_forward_gather_backward(
                        doc.transpose(0, 1).contiguous(),
                        group,
                        dim=0,
                        split_sizes=_cal_split_sizes(padded, layout.cp_size),
                    )
                    .transpose(0, 1)
                    .contiguous()
                )
            inputs = torch.cat(parts, dim=1)
            local_positions = layout.shard(full_positions, -1)
            validity = layout.shard(attention_mask)
        else:
            inputs, local_positions, validity = _shard_embeddings(
                embed_tokens(input_ids),
                full_positions,
                attention_mask,
                layout,
                group,
            )
        if getattr(self.config, "mtp_detach_embedding", False):
            inputs = inputs.detach()
        position_embeddings = rotary_emb(inputs, local_positions)
        inputs = self.pre_fc_norm_embedding(inputs)
        hidden_states = self.pre_fc_norm_hidden(hidden_states)
        batch, length = hidden_states.shape[:2]
        projected = self.fc_hidden(hidden_states.reshape(-1, self.config.hidden_size))
        projected = projected.view(batch, length, self.hc_count, self.config.hidden_size)
        hidden_states = (self.fc_embedding(inputs).unsqueeze(2) + projected).flatten(-2)
        # Add/linear backward retain inputs, not this projection output. Drop
        # its Python reference before the decoder and chunked loss allocate.
        del projected
        hidden_states = self.layers[0](
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=None,
            conv_mask=validity,
            position_ids=local_positions[0] if local_positions.ndim == 3 else local_positions,
            use_cache=False,
            sft_packing_layout=layout,
        )
        head_states = (
            self.hyper_connection_mixer(hidden_states) if self.hyper_connection_mixer is not None else hidden_states
        )
        head_kwargs = {"detach_weight": True} if getattr(self.config, "mtp_detach_lm_head", False) else {}
        # Keep the latest chunk-loss head. Only target layout and document
        # normalization differ: shift globally within each doc, then shard.
        targets = layout.shard(layout.shift(supervised_labels, fill=-100), fill=-100)
        nll = output_layer(head_states, targets=targets, chunk_rows=self.config.sft_chunk_rows, **head_kwargs)
        losses.append(document_weighted_mean(nll, targets, weights, layout, group))
    return losses


def _glm5_linear_attn_forward(self, original, hidden_states, cache_params=None, attention_mask=None, **kwargs):
    layout = kwargs.get("sft_packing_layout") or _decoder_layout.get()
    clean_kwargs = {k: v for k, v in kwargs.items() if not k.startswith("sft_")}
    if layout is None or len(layout.lengths) == 1:
        return original(hidden_states, cache_params=cache_params, attention_mask=attention_mask, **clean_kwargs)
    clean_kwargs.pop("cu_seqlens", None)
    if getattr(self, "_relax_glm5_varlen_kda", True) and cache_params is None:
        cu_seqlens = torch.tensor(layout.offsets, dtype=torch.int64, device=hidden_states.device)
        return original(
            hidden_states,
            cache_params=None,
            attention_mask=attention_mask,
            cu_seqlens=cu_seqlens,
            **clean_kwargs,
        )
    outputs = []
    for a, b in zip(layout.local_offsets[:-1], layout.local_offsets[1:]):
        outputs.append(
            original(
                hidden_states[:, a:b].contiguous(),
                cache_params=cache_params,
                attention_mask=None if attention_mask is None else attention_mask[:, a:b].contiguous(),
                **clean_kwargs,
            )
        )
    return torch.cat(outputs, dim=1)


def _slice_glm5_attention_mask(attention_mask: torch.Tensor | None, a: int, b: int) -> torch.Tensor | None:
    if attention_mask is None:
        return None
    if attention_mask.ndim == 2:
        return attention_mask[:, a:b].contiguous()
    if attention_mask.ndim == 4:
        return attention_mask[:, :, a:b, a:b].contiguous()
    raise ValueError(f"Unsupported GLM-5 attention_mask rank {attention_mask.ndim} for document packing")


def _glm5_dsa_forward(
    self, original, hidden_states, attention_mask=None, past_key_values=None, prev_topk_indices=None, **kwargs
):
    layout = kwargs.get("sft_packing_layout") or _decoder_layout.get()
    clean_kwargs = {k: v for k, v in kwargs.items() if not k.startswith("sft_")}
    if layout is None or len(layout.lengths) == 1:
        return original(
            hidden_states,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            prev_topk_indices=prev_topk_indices,
            **clean_kwargs,
        )
    total_local = layout.local_offsets[-1]
    if prev_topk_indices is not None and prev_topk_indices.shape[1] != total_local:
        raise ValueError(
            f"GLM-5 packed prev_topk_indices length {prev_topk_indices.shape[1]} "
            f"does not match packed sequence length {total_local}"
        )
    outputs = []
    topks = []
    for a, b in zip(layout.local_offsets[:-1], layout.local_offsets[1:]):
        doc_kwargs = dict(clean_kwargs)
        pos = doc_kwargs.get("position_ids")
        if isinstance(pos, torch.Tensor) and pos.shape[-1] == total_local:
            doc_kwargs["position_ids"] = torch.arange(b - a, device=hidden_states.device, dtype=pos.dtype).unsqueeze(0)
        out, _, doc_topk = original(
            hidden_states[:, a:b].contiguous(),
            attention_mask=_slice_glm5_attention_mask(attention_mask, a, b),
            past_key_values=past_key_values,
            prev_topk_indices=None if prev_topk_indices is None else prev_topk_indices[:, a:b].contiguous(),
            **doc_kwargs,
        )
        outputs.append(out)
        if doc_topk is not None:
            topks.append(doc_topk)
    if topks and len(topks) != len(outputs):
        raise ValueError(
            f"Inconsistent GLM-5 DSA top-k outputs across packed documents: "
            f"got {len(topks)} tensors for {len(outputs)} documents"
        )
    return torch.cat(outputs, dim=1), None, (torch.cat(topks, dim=1) if topks else None)


def prepare_packing(model):
    """Install document context before Turbo captures forwards for
    recomputation."""
    layers = list(model.model.language_model.layers)
    if getattr(model, "enable_mtp", False):
        layers.extend(model.mtp.layers)
    for layer in layers:
        _bind(layer, _decoder_forward)
        if getattr(layer, "ple", None) is not None:
            _bind(layer.ple, _ple_forward)
    model._relax_packing_context_installed = True


def install_packing(turbo, args):
    """Install after Turbo's CP and FSDP wrapping, before the first forward."""
    from torch.distributed.fsdp import FSDPModule

    from relax.engine.sft.runtime import is_sft_mode

    from .model_utils import _is_qwen4_exp
    from .models.glm5_next import is_glm5_next
    from .sft_options import get_sft_model_options

    model = turbo.model
    config = turbo.config
    if is_glm5_next(model.config):
        if not is_sft_mode(args):
            raise ValueError("GLM-5.3-Flash document packing currently supports SFT only")
        if args.micro_batch_size != 1 and not config.relax_performance.uses_global_sft_plan:
            raise ValueError(
                "Local document packing requires MBS1; use length rounds for multiple packs per microbatch"
            )
        if not args.calculate_per_token_loss or not get_sft_model_options(model).use_supervised_projection:
            raise ValueError("GLM-5.3-Flash SFT document packing requires per-token loss and supervised projection")
        if config.distributed.tensor_parallel_size != 1 or config.distributed.ulysses_parallel_size != 1:
            raise ValueError("GLM-5.3-Flash document packing currently requires TP=CP=1")
        if not getattr(model, "_relax_packing_context_installed", False):
            raise RuntimeError("Packing context must be installed before activation checkpoint wrapping")
        layers = list(model.model.language_model.layers)
        for layer in layers:
            module = getattr(layer, "self_attn", None)
            if module is None:
                continue
            for child_name, child in module.named_modules():
                if child_name and isinstance(child, FSDPModule):
                    raise ValueError(f"Packing cannot loop over nested FSDP boundary self_attn.{child_name}")
        for layer in layers:
            module = getattr(layer, "self_attn", None)
            if module is None:
                continue
            block_type = getattr(layer, "block_type", None)
            if block_type == "linear_attention":
                module._relax_glm5_varlen_kda = True
                _bind(module, _glm5_linear_attn_forward)
            elif block_type == "deepseek_sparse_attention":
                _bind(module, _glm5_dsa_forward)
            else:
                raise ValueError(f"Unsupported GLM-5.3-Flash block_type for document packing: {block_type!r}")
        return
    if not _is_qwen4_exp(model.config):
        raise ValueError("Document packing currently supports Qwen4-Exp and GLM-5.3-Flash")
    # RL microbatches are document packs, so the MBS1 contract only binds SFT.
    if is_sft_mode(args) and args.micro_batch_size != 1 and not config.relax_performance.uses_global_sft_plan:
        raise ValueError("Local document packing requires MBS1; use length rounds for multiple packs per microbatch")
    if not config.memory.chunk_loss:
        raise ValueError("Document packing requires chunk loss")
    if is_sft_mode(args) and not args.calculate_per_token_loss:
        raise ValueError("SFT document packing requires per-token loss")
    if config.distributed.tensor_parallel_size != 1:
        raise ValueError("Document packing supports TP1 with optional Ulysses CP")
    if getattr(config.distributed, "kv_allgather_parallel_size", 1) != 1:
        raise ValueError("Document packing uses Ulysses CP, not KV-allgather CP")
    layers = list(model.model.language_model.layers)
    if model.enable_mtp:
        layers.extend(model.mtp.layers)
    # PLE runs once per document. VP collectives require equal call counts
    # across ranks, while the planner only equalizes the number of packs.
    distributed = config.distributed
    if (
        getattr(distributed, "vp_plan", None) is not None
        or int(getattr(distributed, "vocab_parallel_size", 1) or 1) > 1
    ) and any(getattr(layer, "ple", None) is not None for layer in layers):
        raise ValueError(
            "Document packing requires replicated PLE tables; disable vp_plan and set vocab_parallel_size=1"
        )
    if not getattr(model, "_relax_packing_context_installed", False):
        raise RuntimeError("Packing context must be installed before activation checkpoint wrapping")
    _bind(model, _model_forward)
    # Keep the vision adapter outside packing: it establishes CPU frame
    # metadata and optional balanced-vision dependencies for feature extraction.
    backbone_attribute = "_relax_model_forward" if getattr(model.model, "_relax_vision_metadata", False) else "forward"
    _bind(model.model, _backbone_forward, backbone_attribute)
    if model.enable_mtp:
        _bind(model.mtp, _mtp_forward)
    for layer in layers:
        for name in ("ple", "linear_attn", "self_attn"):
            module = getattr(layer, name, None)
            if module is None:
                continue
            for child_name, child in module.named_modules():
                if child_name and isinstance(child, FSDPModule):
                    raise ValueError(f"Packing cannot loop over nested FSDP boundary {name}.{child_name}")
    options = config.relax_performance
    for layer in layers:
        if hasattr(layer, "linear_attn"):
            layer.linear_attn._relax_varlen = (
                options.gdn_implementation == "ascendc" and options.causal_conv1d_implementation == "ascendc"
            )
            _bind(layer.linear_attn, _gdn_forward)
        if hasattr(layer, "self_attn"):
            layer.self_attn._relax_varlen = (
                options.attention_implementation == "ascendc_grouped"
                and options.qsa_indexer_implementation == "ascendc"
            )
            _bind(layer.self_attn, _qsa_forward)
