# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Unit tests for Megatron & FSDPTurbo Shard P2P with MTP/speculative fallback."""

from __future__ import annotations

import json
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from relax.backends.sglang import shard_p2p_loader as ldr
from relax.distributed.checkpoint_service.backends.shard_p2p import colocate_driver as cd
from relax.distributed.checkpoint_service.backends.shard_p2p import common as cm
from relax.distributed.checkpoint_service.backends.shard_p2p import fsdp_turbo_source as fsrc
from relax.distributed.checkpoint_service.backends.shard_p2p.protocol import decode_command, encode_command
from relax.utils.device import AcceleratorType


def test_mtp_admission_megatron_and_fsdp_turbo() -> None:
    base = dict(
        use_shard_p2p_weight_sync=True,
        train_backend="megatron",
        colocate=True,
        megatron_to_hf_mode="bridge",
        sglang_speculative_algorithm="EAGLE",
        enable_mtp_training=True,
    )
    cuda, npu = AcceleratorType.CUDA, AcceleratorType.NPU
    assert cm.shard_p2p_admission_reason(NS(**base), accelerator_type=cuda) is None
    async_args = NS(**{**base, "colocate": False, "fully_async": True, "sglang_speculative_algorithm": "NEXTN"})
    assert cm.shard_p2p_admission_reason(async_args, accelerator_type=cuda) is None
    turbo = NS(
        use_shard_p2p_weight_sync=True,
        train_backend="fsdp_turbo",
        colocate=True,
        sglang_speculative_algorithm="EAGLE",
        enable_mtp_training=True,
    )
    assert cm.shard_p2p_admission_reason(turbo, accelerator_type=cuda) is None
    assert cm.shard_p2p_admission_reason(turbo, accelerator_type=npu) is None
    infos = [
        {"device": d, "speculative_algorithm": "EAGLE", "custom_weight_loader": [cm.SHARD_P2P_LOADER]}
        for d in ("cuda", "npu")
    ]
    assert cd.validate_shard_p2p_server_infos(infos, require_loader=True) is None


def test_megatron_and_fsdp_turbo_sources_exclude_mtp(monkeypatch: pytest.MonkeyPatch) -> None:
    from relax.distributed.checkpoint_service.backends.shard_p2p import unified_source as us

    def _tp(n: str, v: torch.Tensor, *_a) -> list[dict]:
        s = list(v.shape)
        r = {"hf": f"hf.{n}", "source": n, "global_shape": s, "offset": [0, 0], "shape": s}
        return [{**r, "storage_offset": 0, "stride": s[-1], "dtype": str(v.dtype), "itemsize": v.element_size()}]

    monkeypatch.setattr("relax.backends.megatron.weight_update.tp_shard_source.local_tp_regions", _tp)
    mp = NS(hf_param={"gate": "hf.g", "up": "hf.u"}, transpose_on_export=False)
    br = NS(
        init_tasks=lambda: None,
        _bridge_expert_transposes_down=False,
        _quantization_config=None,
        _lookup_task=lambda _n: (None, NS(mapping=mp)),
        _lookup_mapping=lambda _n: (None, mp),
    )
    w = torch.randn(4, 4, dtype=torch.bfloat16)
    items = [
        ("decoder.layers.0.self_attn.linear_proj.weight", w, (4, 4), None),
        ("mtp.layers.0.eh_proj.weight", w, (4, 4), None),
        ("mtp.layers.0.transformer_layer.mlp.experts.linear_fc1.weight0", w, None, None),
        ("model.nextn.layers.0.self_attn.linear_proj.weight", w, (4, 4), None),
    ]
    regs, m2l, cand, src = us._collect_direct_sources_core(
        0, items, bridge_converter=br, args=NS(vocab_size=None), parallel_coords=(0, 0, 0, 0, 1, 0, 1, 0)
    )
    assert list(cand) == ["hf.decoder.layers.0.self_attn.linear_proj.weight"]
    assert set(m2l) == set(src) == {"decoder.layers.0.self_attn.linear_proj.weight"} and len(regs) == 1

    # FSDPTurbo: both default_fsdp_turbo_export_spec and custom export_descriptor exclude MTP/NextN.
    assert fsrc.default_fsdp_turbo_export_spec("mtp.0.mlp.experts.gate_up_proj", (2, 8, 4)).fallback_only is True
    named = [
        ("model.layers.0.self_attn.q_proj.weight", torch.nn.Parameter(w.clone())),
        ("mtp.layers.0.eh_proj.weight", torch.nn.Parameter(w.clone())),
        ("layers.0.mtp.0.mlp.experts.gate_up_proj", torch.nn.Parameter(torch.randn(2, 8, 4, dtype=torch.bfloat16))),
        ("model.nextn.layers.0.fc.weight", torch.nn.Parameter(w.clone())),
    ]
    custom_desc = lambda rn, sh: fsrc.FSDPTurboExportSpec(
        rn, (fsrc.FSDPTurboExportPart(rn, sh, tuple(slice(0, d) for d in sh)),)
    )
    bres = fsrc.UnifiedFSDPTurboSource(
        torch.nn.Module(), rank=0, world_size=1, export_descriptor=custom_desc, named_params_fn=lambda: named
    ).build()
    assert list(bres.candidate_specs) == ["model.layers.0.self_attn.q_proj.weight"]
    assert bres.rejected_logical_params == frozenset(n for n, _ in named[1:])


def test_rpc_launchers_target_only_across_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    from relax.backends.fsdp_turbo import weight_update as ft_wu
    from relax.backends.sglang import sglang_engine as se_mod
    from relax.distributed.checkpoint_service.backends import device_direct as dd_mod

    eng, req = object.__new__(se_mod.SGLangEngine), Mock(return_value={"success": True})
    monkeypatch.setattr(eng, "_make_request", req)
    eng.update_weights_from_tensor(["s"], load_format="flattened_bucket", flush_cache=False)
    assert "disable_draft_model" not in req.call_args.args[1] and "selector" not in req.call_args.args[1]
    eng.update_weights_from_tensor(["s"], load_format=cm.SHARD_P2P_LOADER, disable_draft_model=True, selector="target")
    assert req.call_args.args[1]["disable_draft_model"] is True and req.call_args.args[1]["selector"] == "target"

    fake_a = NS(make_request=NS(remote=Mock(return_value="ref")))
    assert (
        dd_mod.DeviceDirectBackend._make_shard_p2p_rpc_launcher([fake_a], [2])(fake_a, encode_command("retire"))
        == "ref"
    )
    p_a = fake_a.make_request.remote.call_args.args[1]
    assert p_a["selector"] == "target" and p_a["disable_draft_model"] is True

    fake_ft = NS(update_weights_from_tensor=NS(remote=Mock(return_value="ref")))
    assert ft_wu._make_shard_p2p_rpc_launcher([fake_ft], [2])(fake_ft, encode_command("retire")) == "ref"
    kw_ft = fake_ft.update_weights_from_tensor.remote.call_args.kwargs
    assert kw_ft["selector"] == "target" and kw_ft["disable_draft_model"] is True


def test_colocate_megatron_rpc_launcher_target_only() -> None:
    pytest.importorskip("megatron.core")
    pytest.importorskip("sglang.srt.utils")
    from relax.backends.megatron.weight_update.update_weight_from_tensor import UpdateWeightFromTensor

    fake = NS(update_weights_from_tensor=NS(remote=Mock(return_value="ref")))
    assert UpdateWeightFromTensor._make_shard_p2p_rpc_launcher([fake], [2])(fake, encode_command("retire")) == "ref"
    kw = fake.update_weights_from_tensor.remote.call_args.kwargs
    assert kw["selector"] == "target" and kw["disable_draft_model"] is True


def test_unshared_draft_embed_and_lm_head_rejection() -> None:
    def _mk(
        ew: torch.nn.Parameter | None, hw: torch.nn.Parameter, *, tied: bool = False, head_attr: str = "lm_head"
    ) -> torch.nn.Module:
        m = torch.nn.Module()
        m.config, m.model = NS(tie_word_embeddings=tied), torch.nn.Module()
        if head_attr == "shared_head":
            m.shared_head = torch.nn.Module()
            m.shared_head.head = torch.nn.Module()
            m.shared_head.head.weight = hw
        else:
            m.lm_head = torch.nn.Module()
            m.lm_head.weight = hw
        if ew is not None:
            m.model.embed_tokens = torch.nn.Module()
            m.model.embed_tokens.weight = ew
        return m

    p = lambda r=16: torch.nn.Parameter(torch.randn(r, 8, dtype=torch.bfloat16))
    ew, hw = p(), p()
    cand = {k: {"shape": [16, 8], "dtype": "torch.bfloat16"} for k in ("model.embed_tokens.weight", "lm_head.weight")}
    t, t_last = _mk(ew, hw), _mk(None, hw)
    rej = lambda tgt, d, c=cand: ldr._unshared_draft_logical_rejections(tgt, dict(tgt.named_parameters()), c, (d,))
    assert rej(t, _mk(ew, hw)) == set() and rej(t, _mk(ew, hw, head_attr="shared_head")) == set()
    assert rej(t_last, _mk(p(), hw)) == {"model.embed_tokens.weight"}
    assert rej(t, _mk(ew, p(8))) == {"lm_head.weight"} and rej(t, _mk(ew, p(8), head_attr="shared_head")) == {
        "lm_head.weight"
    }
    tied_cand = {"model.embed_tokens.weight": cand["model.embed_tokens.weight"]}
    assert rej(_mk(ew, hw, tied=True), _mk(ew, p(8)), tied_cand) == {"model.embed_tokens.weight"}
    regs, rej_list = ldr.describe_target_regions_with_rejections(
        t_last, 0, cand, valid_tp_pairs={(0, 1)}, draft_models=(_mk(p(), hw),)
    )
    assert {r["hf"] for r in regs} == {"lm_head.weight"} and rej_list == ["model.embed_tokens.weight"]


def test_multilayer_draft_audit_and_per_engine_zero_draft(monkeypatch: pytest.MonkeyPatch) -> None:
    tgt, d0, d1 = (torch.nn.Linear(4, 4, bias=False) for _ in range(3))
    for m, val in ((tgt, 1.0), (d0, 2.0), (d1, 3.0)):
        m.weight.data.fill_(val)
    wrap = lambda m: NS(weight_updater=NS(get_model=lambda: m))

    class FakeManager:
        def _select_runners(self, selector: str = "all"):
            tr, dr = [("target", wrap(tgt))], [("draft_step_0", wrap(d0)), ("draft_step_1", wrap(d1))]
            return tr if selector == "target" else dr if selector == "draft" else tr + dr

        def update_weights_from_tensor(self, req):
            ldr.control(tgt, req["weights"])
            return NS(success=True, message="Success")

    monkeypatch.setattr(ldr, "_get_worker_context", lambda: (0, 0, 0, None))
    ldr.install_reply_forwarder(FakeManager)
    mgr = FakeManager()
    call = lambda op, pl=None: mgr.update_weights_from_tensor({"weights": encode_command(op, pl)})
    fps = json.loads(call("fingerprints").message)["replies"][0]["fingerprints"]
    assert not hasattr(tgt, "_relax_shard_p2p_draft_models") and {"weight", "draft.weight", "draft1.weight"} <= set(
        fps
    )
    call("zero_params")
    assert torch.count_nonzero(tgt.weight) == 0 and d0.weight[0, 0] == 2.0 and d1.weight[0, 0] == 3.0
    call("zero_params", {"zero_draft": True})
    assert torch.count_nonzero(d0.weight) == 0 and torch.count_nonzero(d1.weight) == 0

    same = cd.layout_uses_target_checkpoint_for_draft
    assert same({"model_path": "/c", "speculative_draft_model_path": "/c/"}) is True
    assert same({"model_path": "/c", "speculative_draft_model_path": None}) is True
    assert same({"model_path": "/c", "speculative_draft_model_path": "/other"}) is False
    rev_bad = {
        "model_path": "/c",
        "revision": "r1",
        "speculative_draft_model_path": "/c",
        "speculative_draft_model_revision": "r2",
    }
    assert same(rev_bad) is False and same({"model_path": "/c"}) is False

    seen: list[tuple[str, dict]] = []

    def _launch(eng: str, payload: list[tuple[str, torch.Tensor]]) -> dict:
        cmd = decode_command(payload)
        seen.append((eng, cmd))
        return {
            "success": True,
            "message": json.dumps({"op": cmd["op"], "replies": [{"tp_rank": 0, "fingerprints": {}}]}),
        }

    sess = cd.ConsistencyAuditSession.capture_native_baseline(
        engines=["e0", "e1"],
        rank=0,
        gloo_group=None,
        rpc_launcher=_launch,
        rpc_waiter=list,
        label="t",
        run_native_sync=lambda: None,
        zero_draft=[True, False],
    )
    sess.run_pre_sync_verify(
        NS(sync_direct_weights=lambda **_k: None), version=1, source_tensors={}, sync_rpc_launcher=_launch
    )
    assert [(e, bool(c.get("zero_draft"))) for e, c in seen if c["op"] == "zero_params"] == [
        ("e0", True),
        ("e1", False),
        ("e0", True),
        ("e1", False),
    ]

    from relax.backends.fsdp_turbo.weight_update import FSDPTurboUpdateWeight

    # Legacy SGLang (<0.5.21) fallback without _select_runners resolves draft runners & deduplicates.
    legacy_mgr = NS(
        tp_worker=NS(model_runner=NS(model=tgt)),
        draft_worker=NS(
            draft_model_runner=NS(model=d0),
            _draft_worker=NS(draft_runners=[NS(model=d0), NS(model=d1)], draft_runner=NS(model=d1)),
        ),
    )
    assert ldr._resolve_target_and_draft_models(legacy_mgr) == ((tgt,), (d0, d1))

    ft = object.__new__(FSDPTurboUpdateWeight)
    ft.args, ft.rollout_engines = NS(enable_mtp_training=True), ["e0", "e1"]
    ft._engine_layouts = [
        {"model_path": "/c", "speculative_draft_model_path": "/c/"},
        {"model_path": "/c", "speculative_draft_model_path": "/other"},
    ]
    ft._engine_server_infos = []
    ft._named_weights = lambda: [("model.model.layers.0.q_proj.weight", tgt.weight)]
    assert ft._shard_p2p_audit_zero_draft() is False
    ft._named_weights = lambda: [("model.mtp.layers.0.fc.weight", tgt.weight)]
    assert ft._shard_p2p_audit_zero_draft() == [True, False]
    ft._engine_layouts = []
    assert ft._shard_p2p_audit_zero_draft() is False


def test_async_mtp_same_checkpoint_eagle_syncs_and_audits_draft(monkeypatch) -> None:
    """Explicit EAGLE with `--enable-mtp-training` and matching checkpoint/revision
    must pass `selector="all"` on DCS fallback, set `zero_draft=True` in audit,
    and update draft parameters while keeping separate frozen drafts untouched."""
    from unittest.mock import Mock

    from relax.backends.sglang.sglang_engine import _should_sync_speculative_draft
    from relax.distributed.checkpoint_service.backends import device_direct as dd

    same_cfg = {"model_path": "/policy", "speculative_algorithm": "EAGLE", "speculative_draft_model_path": "/policy/"}
    sep_cfg = {"model_path": "/policy", "speculative_algorithm": "EAGLE", "speculative_draft_model_path": "/other"}
    assert _should_sync_speculative_draft(NS(enable_mtp_training=True), same_cfg) is True
    assert _should_sync_speculative_draft(NS(enable_mtp_training=False), same_cfg) is False
    assert _should_sync_speculative_draft(NS(enable_mtp_training=True), sep_cfg) is False

    be = object.__new__(dd.DeviceDirectBackend)
    be.args = NS(enable_mtp_training=True)
    be._group_name, be._model_update_groups, be.weight_version = "pp0", object(), 1
    be.lock = NS(acquire=NS(remote=lambda: True), release=NS(remote=lambda: None))
    be.rollout_topology = {
        "0": {"metadata": {"sync_nextn_draft": _should_sync_speculative_draft(be.args, same_cfg)}},
        "1": {"metadata": {"sync_nextn_draft": _should_sync_speculative_draft(be.args, sep_cfg)}},
    }

    trained_mtp = torch.full((2, 2), 5.0)
    models = {
        0: (torch.nn.Linear(2, 2, bias=False), torch.nn.Linear(2, 2, bias=False)),
        1: (torch.nn.Linear(2, 2, bias=False), torch.nn.Linear(2, 2, bias=False)),
    }
    with torch.no_grad():
        models[0][1].weight.fill_(1.0)
        models[1][1].weight.fill_(9.0)
    for tgt_m, draft_m in models.values():
        tgt_m._relax_shard_p2p_draft_models = (draft_m,)

    payloads: dict[int, dict] = {}

    def _make_eng(rank: int):
        def _req(endpoint: str, payload: dict, **_k):
            assert endpoint == "/update_weights_from_distributed"
            payloads[rank] = payload
            if payload.get("selector") == "all":
                with torch.no_grad():
                    models[rank][1].weight.copy_(trained_mtp)
            return {"success": True}

        return NS(make_request=NS(remote=_req))

    be.rollout_engines = {0: _make_eng(0), 1: _make_eng(1)}
    monkeypatch.setattr(dd.ray, "get", lambda v: v)
    monkeypatch.setattr(dd.dist, "broadcast", Mock())

    zero_draft = be._shard_p2p_audit_zero_draft()
    assert zero_draft == [True, False]
    for r, zd in enumerate(zero_draft):
        ldr._handle_zero_params(models[r][0], 0, zero_draft=zd)
    assert torch.count_nonzero(models[0][1].weight) == 0 and models[1][1].weight[0, 0] == 9.0

    be._update_bucket_weights_from_distributed([("mtp.layers.0.fc.weight", trained_mtp)])
    assert payloads[0].get("selector") == "all" and "selector" not in payloads[1]
    assert torch.equal(models[0][1].weight, trained_mtp) and models[1][1].weight[0, 0] == 9.0
