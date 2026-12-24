# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Unit tests for Shard P2P main-model direct sync with MTP/speculative native
fallback."""

from __future__ import annotations

import json
import sys
import types
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from relax.backends.sglang import shard_p2p_loader as ldr
from relax.distributed.checkpoint_service.backends.shard_p2p.colocate_driver import (
    validate_shard_p2p_server_infos,
)
from relax.distributed.checkpoint_service.backends.shard_p2p.common import (
    SHARD_P2P_LOADER,
    shard_p2p_admission_reason,
)
from relax.distributed.checkpoint_service.backends.shard_p2p.protocol import encode_command
from relax.utils.device import AcceleratorType


def _install_fake_sglang_linear_types(monkeypatch: pytest.MonkeyPatch) -> tuple[type, type]:
    mod_lin = types.ModuleType("sglang.srt.layers.linear")
    mod_emb = types.ModuleType("sglang.srt.layers.vocab_parallel_embedding")

    class UnquantizedEmbeddingMethod:
        pass

    class VocabParallelEmbedding(torch.nn.Module):
        def __init__(self, vocab: int, hidden: int) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(vocab, hidden, dtype=torch.bfloat16))
            self.weight.output_dim = 0
            self.weight.weight_loader = self.weight_loader
            self.quant_method = UnquantizedEmbeddingMethod()
            self.tp_rank = 0
            self.tp_size = 1
            self.org_vocab_size = vocab
            self.num_embeddings = vocab
            self.num_embeddings_per_partition = vocab
            self.shard_indices = NS(
                org_vocab_start_index=0,
                org_vocab_end_index=vocab,
                num_org_elements=vocab,
                added_vocab_start_index=vocab,
                added_vocab_end_index=vocab,
                num_added_elements=0,
            )

        def weight_loader(self, param, loaded):
            param.data.copy_(loaded)

    class ParallelLMHead(VocabParallelEmbedding):
        pass

    VocabParallelEmbedding.__module__ = "sglang.srt.layers.vocab_parallel_embedding"
    ParallelLMHead.__module__ = "sglang.srt.layers.vocab_parallel_embedding"
    mod_emb.VocabParallelEmbedding = VocabParallelEmbedding
    mod_emb.ParallelLMHead = ParallelLMHead
    monkeypatch.setitem(sys.modules, "sglang.srt.layers.linear", mod_lin)
    monkeypatch.setitem(sys.modules, "sglang.srt.layers.vocab_parallel_embedding", mod_emb)
    return VocabParallelEmbedding, ParallelLMHead


def test_mtp_and_speculative_admission_enabled() -> None:
    base = dict(
        use_shard_p2p_weight_sync=True,
        train_backend="megatron",
        colocate=True,
        fully_async=False,
        hybrid=False,
        rollout_external=False,
        megatron_to_hf_mode="bridge",
        use_megatron_fsdp=False,
        sglang_speculative_algorithm="EAGLE",
        enable_mtp_training=True,
    )
    assert shard_p2p_admission_reason(NS(**base), accelerator_type=AcceleratorType.CUDA) is None
    assert (
        shard_p2p_admission_reason(
            NS(**{**base, "colocate": False, "fully_async": True, "sglang_speculative_algorithm": "NEXTN"}),
            accelerator_type=AcceleratorType.CUDA,
        )
        is None
    )
    infos = [
        {
            "device": "cuda",
            "speculative_algorithm": "EAGLE",
            "speculative_draft_model_path": "/ckpt",
            "custom_weight_loader": [SHARD_P2P_LOADER],
        }
    ]
    assert validate_shard_p2p_server_infos(infos, require_loader=True) is None


def test_unified_source_excludes_all_mtp_params_from_direct_candidates(monkeypatch: pytest.MonkeyPatch) -> None:
    from relax.distributed.checkpoint_service.backends.shard_p2p import unified_source as us

    monkeypatch.setattr(
        "relax.backends.megatron.weight_update.tp_shard_source.local_tp_regions",
        lambda info_name, value, _task, _tp_r, _tp_sz: [
            {
                "hf": f"hf.{info_name}",
                "source": info_name,
                "global_shape": list(value.shape),
                "offset": [0, 0],
                "shape": list(value.shape),
                "storage_offset": 0,
                "stride": value.shape[-1],
                "dtype": str(value.dtype),
                "itemsize": value.element_size(),
            }
        ],
    )
    fake_mapping = NS(hf_param={"gate": "hf.gate.weight", "up": "hf.up.weight"}, transpose_on_export=False)
    fake_bridge = NS(
        init_tasks=lambda: None,
        _bridge_expert_transposes_down=False,
        _quantization_config=None,
        _lookup_task=lambda _name: (None, NS(mapping=fake_mapping)),
        _lookup_mapping=lambda _name: (None, fake_mapping),
    )
    w = torch.randn(4, 4, dtype=torch.bfloat16)
    items = [
        ("decoder.layers.0.self_attn.linear_proj.weight", w, (4, 4), None),
        ("mtp.layers.0.eh_proj.weight", w, (4, 4), None),
        ("mtp.layers.0.transformer_layer.self_attn.linear_proj.weight", w, (4, 4), None),
        ("mtp.layers.0.transformer_layer.mlp.experts.linear_fc1.weight0", w, None, None),
        ("model.nextn.layers.0.self_attn.linear_proj.weight", w, (4, 4), None),
    ]
    regions, m2l, cand_specs, src_tensors = us._collect_direct_sources_core(
        rank=0,
        items_iter=items,
        bridge_converter=fake_bridge,
        args=NS(vocab_size=None, use_megatron_fsdp=False),
        parallel_coords=(0, 0, 0, 0, 1, 0, 1, 0),
    )
    assert list(cand_specs.keys()) == ["hf.decoder.layers.0.self_attn.linear_proj.weight"]
    assert set(m2l.keys()) == {"decoder.layers.0.self_attn.linear_proj.weight"}
    assert set(src_tensors.keys()) == {"decoder.layers.0.self_attn.linear_proj.weight"}
    assert len(regions) == 1


def test_shard_p2p_rpc_launchers_disable_draft_model(monkeypatch: pytest.MonkeyPatch) -> None:
    from relax.backends.sglang import sglang_engine as se_mod
    from relax.distributed.checkpoint_service.backends import device_direct as dd_mod

    # 1. SGLangEngine.update_weights_from_tensor forwards disable_draft_model / selector only when set.
    eng = object.__new__(se_mod.SGLangEngine)
    req_mock = Mock(return_value={"success": True})
    monkeypatch.setattr(eng, "_make_request", req_mock)
    eng.update_weights_from_tensor(["s"], load_format="flattened_bucket", flush_cache=False)
    assert "disable_draft_model" not in req_mock.call_args.args[1]
    assert "selector" not in req_mock.call_args.args[1]

    req_mock.reset_mock()
    eng.update_weights_from_tensor(
        ["s"], load_format=SHARD_P2P_LOADER, flush_cache=False, disable_draft_model=True, selector="target"
    )
    assert req_mock.call_args.args[1]["disable_draft_model"] is True
    assert req_mock.call_args.args[1]["selector"] == "target"

    # 2. Fully-async DeviceDirect launcher sends disable_draft_model=True.
    fake_async_eng = NS(make_request=NS(remote=Mock(return_value="async_ref")))
    async_launcher = dd_mod.DeviceDirectBackend._make_shard_p2p_rpc_launcher([fake_async_eng], [2], timeout_s=30.0)
    assert async_launcher(fake_async_eng, encode_command("retire")) == "async_ref"
    endpoint, payload = fake_async_eng.make_request.remote.call_args.args
    assert endpoint == "/update_weights_from_tensor"
    assert payload["load_format"] == SHARD_P2P_LOADER
    assert payload["disable_draft_model"] is True


def test_colocate_shard_p2p_rpc_launcher_disables_draft_model() -> None:
    pytest.importorskip("megatron.core", reason="UpdateWeightFromTensor requires megatron.core")
    pytest.importorskip("sglang.srt.utils", reason="tensor weight updates require SGLang serialization")
    from relax.backends.megatron.weight_update.update_weight_from_tensor import UpdateWeightFromTensor

    fake_actor = NS(update_weights_from_tensor=NS(remote=Mock(return_value="ref")))
    col_launcher = UpdateWeightFromTensor._make_shard_p2p_rpc_launcher([fake_actor], [2])
    assert col_launcher(fake_actor, encode_command("retire")) == "ref"
    col_kwargs = fake_actor.update_weights_from_tensor.remote.call_args.kwargs
    assert col_kwargs["load_format"] == SHARD_P2P_LOADER
    assert col_kwargs["disable_draft_model"] is True


def test_draft_unshared_embed_and_lm_head_rejection(monkeypatch: pytest.MonkeyPatch) -> None:
    VocabEmb, LMHead = _install_fake_sglang_linear_types(monkeypatch)

    class TargetModel(torch.nn.Module):
        def __init__(self, *, with_embed: bool = True, with_head: bool = True, tied: bool = False) -> None:
            super().__init__()
            self.config = NS(tie_word_embeddings=tied)
            self.model = torch.nn.Module()
            if with_embed:
                self.model.embed_tokens = VocabEmb(16, 8)
            if with_head:
                self.lm_head = LMHead(16, 8)

    class DraftModel(torch.nn.Module):
        def __init__(self, embed_weight: torch.nn.Parameter, head_weight: torch.nn.Parameter) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            self.model.embed_tokens = torch.nn.Module()
            self.model.embed_tokens.weight = embed_weight
            self.lm_head = torch.nn.Module()
            self.lm_head.weight = head_weight

    cand = {
        "model.embed_tokens.weight": {"shape": [16, 8], "dtype": "torch.bfloat16"},
        "lm_head.weight": {"shape": [16, 8], "dtype": "torch.bfloat16"},
    }

    # Case 1: Draft aliases target embed_tokens & lm_head -> both stay direct.
    target = TargetModel()
    shared_draft = DraftModel(target.model.embed_tokens.weight, target.lm_head.weight)
    regs, rej = ldr.describe_target_regions_with_rejections(
        target, 0, cand, valid_tp_pairs={(0, 1)}, draft_models=(shared_draft,)
    )
    assert rej == []
    assert {r["hf"] for r in regs} == {"model.embed_tokens.weight", "lm_head.weight"}

    # Case 2: PP > 1 last stage — target omits embed_tokens while draft owns an unshared copy.
    target_last_pp = TargetModel(with_embed=False, with_head=True)
    pp_draft = DraftModel(
        torch.nn.Parameter(torch.randn(16, 8, dtype=torch.bfloat16)),
        target_last_pp.lm_head.weight,
    )
    regs, rej = ldr.describe_target_regions_with_rejections(
        target_last_pp, 0, cand, valid_tp_pairs={(0, 1)}, draft_models=(pp_draft,)
    )
    assert rej == ["model.embed_tokens.weight"]
    assert {r["hf"] for r in regs} == {"lm_head.weight"}

    # Case 3: Draft holds a separate cloned lm_head (e.g. hot_token_id) -> lm_head falls back.
    cloned_head_draft = DraftModel(
        target.model.embed_tokens.weight,
        torch.nn.Parameter(torch.randn(8, 8, dtype=torch.bfloat16)),
    )
    regs, rej = ldr.describe_target_regions_with_rejections(
        target, 0, cand, valid_tp_pairs={(0, 1)}, draft_models=(cloned_head_draft,)
    )
    assert rej == ["lm_head.weight"]
    assert {r["hf"] for r in regs} == {"model.embed_tokens.weight"}


def test_reply_forwarder_and_audit_draft_fingerprints_and_zeroing(monkeypatch: pytest.MonkeyPatch) -> None:
    target = torch.nn.Linear(4, 4, bias=False)
    draft = torch.nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        target.weight.fill_(1.5)
        draft.weight.fill_(2.5)

    class FakeManager:
        def _select_runners(self, selector: str = "all"):
            all_runners = [
                ("target", NS(weight_updater=NS(get_model=lambda: target))),
                ("draft", NS(weight_updater=NS(get_model=lambda: draft))),
            ]
            if selector == "target":
                return [all_runners[0]]
            return all_runners

        def update_weights_from_tensor(self, req):
            ldr.control(target, req["weights"])
            return NS(success=True, message="Success")

    monkeypatch.setattr(ldr, "_get_worker_context", lambda: (0, 0, 0, None))
    ldr.install_reply_forwarder(FakeManager)
    mgr = FakeManager()

    # 1. Fingerprints capture both target and draft.* without leaking draft refs after the call.
    res_fp = mgr.update_weights_from_tensor({"weights": encode_command("fingerprints")})
    assert not hasattr(target, "_relax_shard_p2p_draft_models")
    fps = json.loads(res_fp.message)["replies"][0]["fingerprints"]
    assert "weight" in fps and "draft.weight" in fps
    assert fps["weight"] != fps["draft.weight"]

    # 2. zero_params(zero_draft=False) preserves draft weights while zeroing target.
    mgr.update_weights_from_tensor({"weights": encode_command("zero_params")})
    assert torch.count_nonzero(target.weight) == 0
    assert torch.allclose(draft.weight, torch.full_like(draft.weight, 2.5))

    # 3. zero_params(zero_draft=True) zeroes both target and draft.
    with torch.no_grad():
        target.weight.fill_(3.0)
    mgr.update_weights_from_tensor({"weights": encode_command("zero_params", {"zero_draft": True})})
    assert torch.count_nonzero(target.weight) == 0
    assert torch.count_nonzero(draft.weight) == 0
