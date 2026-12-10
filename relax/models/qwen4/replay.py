# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Qwen4 QSA rollout replay: frozen CP1, document-local complete R4 blocks."""

from typing import Any


def validate_indexer_replay_args(args: Any) -> list[str]:
    from relax.distributed.replay_manager.core import enable_reference_replay
    from relax.utils.env import Envs
    from relax.utils.misc import get_hf_config

    config = get_hf_config(args.hf_checkpoint)
    config = getattr(config, "text_config", config)
    unsupported = []
    if config.model_type != "qwen4_moe_text":
        unsupported.append("QSA replay requires Qwen4")
    if tuple(
        getattr(config, name, None)
        for name in (
            "indexer_compress_ratio",
            "indexer_budget",
            "indexer_n_heads",
            "indexer_kv_heads",
            "indexer_head_dim",
        )
    ) != (4, 2048, 4, 1, 128):
        unsupported.append("QSA replay requires R4/budget2048/4Q/1KV/D128")
    if args.context_parallel_size != 1 or args.pipeline_model_parallel_size != 1:
        unsupported.append("QSA replay currently requires CP1/PP1")
    if args.tensor_model_parallel_size != 1 or args.sequence_parallel:
        unsupported.append("QSA replay currently requires TP1 without sequence parallelism")
    if args.multimodal_keys is not None:
        unsupported.append("QSA replay currently requires text input")
    if Envs.RELAX_QWEN38_QSA_COMMUNITY_BACKEND != "mixed" or Envs.RELAX_QWEN38_QSA_FUSED_ATTENTION:
        unsupported.append("QSA replay requires mixed attention without fused attention")
    if not Envs.RELAX_QWEN38_QSA_TP_SELECTOR or Envs.RELAX_QWEN38_QSA_FUSED_SELECTOR:
        unsupported.append("QSA replay requires the TP selector without fused selector")
    if Envs.RELAX_QWEN38_QSA_SELECTOR_BACKEND not in {"torch", "radix"}:
        unsupported.append("QSA replay requires torch/radix selector")
    chunked = getattr(args, "sglang_chunked_prefill_size", None)
    if chunked is not None and chunked <= 0:
        unsupported.append("QSA replay requires enabled chunked prefill")
    context = args.sglang_context_length or config.max_position_embeddings
    if not 0 < context <= 262144:
        unsupported.append("QSA bitmap requires context<=262144")
    if not unsupported:
        enable_reference_replay()
    return unsupported


validate_indexer_replay_args.handles_context_parallel_layout = True


def initialize(args: Any) -> None:
    from relax.distributed.replay_manager.core import replay_data_manager

    if args.use_rollout_indexer_replay and not replay_data_manager.uses_references:
        raise ValueError("QSA replay requires reference delivery")


initialize.validate_indexer_replay_args = validate_indexer_replay_args


def prepare(actor: Any, data_iterator: list[Any], num_microbatches: list[int], readers: Any, cache: Any) -> None:
    from relax.distributed.replay_manager._qsa_source import QSABitmapReadState, QSABitmapSource
    from relax.distributed.replay_manager.backend.megatron import consumer_batch_layout
    from relax.distributed.replay_manager.consumer import ConsumerRecord
    from relax.distributed.replay_manager.ref_data import REFERENCE_FIELD, selection_route_spans
    from relax.utils import device as device_utils
    from relax.utils.training.indexer_replay import IndexerReplay

    config = actor.model[0].module.config
    if len(actor.model) != 1 or config.context_parallel_size != 1 or config.qsa_indexer_loss_coeff != 0:
        raise ValueError("QSA replay requires frozen CP1/PP1 indexers")
    layers = []
    for name, module in actor.model[0].named_modules():
        if type(module).__name__ == "QSAIndexer":
            if any(parameter.requires_grad for parameter in module.parameters()):
                raise ValueError("QSA rollout replay requires frozen indexer parameters")
            layers.append(module.layer_number)
    layers = sorted(set(layers))
    if not layers:
        raise ValueError("QSA replay found no indexer layers")
    IndexerReplay.begin_step(layers)
    config.relax_use_indexer_replay = True
    state = QSABitmapReadState()
    cache._ordered_stats = state.stats
    for iterator in data_iterator:
        iterator.reset()
    try:
        for microbatch in range(sum(num_microbatches)):
            batch = data_iterator[0].get_next([REFERENCE_FIELD, "tokens"])
            lengths = [len(tokens) for tokens in batch["tokens"]]
            spans = [selection_route_spans(value["indexer"], "indexer") for value in batch[REFERENCE_FIELD]]
            if any(len(value) != 1 for value in spans):
                raise ValueError("QSA replay requires one contiguous reference per sample")
            refs = list(dict.fromkeys(span.ref for values in spans for span in values))
            if any(ref.layers != len(layers) for ref in refs):
                raise ValueError("QSA capture layer map differs from training")
            layout = consumer_batch_layout(actor.args, refs, lengths, sequence_parallel=False, sample_spans=spans)
            with readers.reader(refs) as reader:
                for slot, layer in enumerate(layers):
                    source = QSABitmapSource(reader, layout, slot, device_utils.make_current_torch_device(), state)
                    try:
                        IndexerReplay._layers[layer].channel.bind(ConsumerRecord("indexer", microbatch, source))
                    except BaseException:
                        source.release()
                        raise
        state.start()
    except BaseException:
        IndexerReplay.clear()
        raise
    finally:
        for iterator in data_iterator:
            iterator.reset()
