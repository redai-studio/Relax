# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise the HY4 runtime flags and both sides of the PP boundary without
weights."""

from types import SimpleNamespace

import pytest
import torch

from relax.models.hy_v4_flash.bridge import Hy4Provider
from relax.models.hy_v4_flash.model import Stage
from relax.utils.misc import load_function


def test_hy4_runtime_refresh_and_pack():
    provider = object.__new__(Hy4Provider)
    provider.relax_is_multimodal = False
    # The provider is first inspected before its configure_runtime call.
    args = SimpleNamespace(
        multimodal_keys={"image": "images"},
        is_vl_model=provider.relax_is_multimodal,
        multimodal_input_packer_path=provider.relax_multimodal_input_packer_path,
        first_stage_only_mm_fields=provider.relax_first_stage_only_mm_fields,
    )
    provider.configure_runtime(args)
    assert provider.relax_is_multimodal and args.is_vl_model
    assert args.first_stage_only_mm_fields == ("pixel_values",)
    pack = load_function(args.multimodal_input_packer_path)
    geometry = {"image_spans": torch.tensor([[1, 3]]), "image_grid_hws": torch.tensor([[2, 4]])}
    pixels = torch.zeros(8, 768)
    first = pack([dict(geometry, pixel_values=pixels), None], [5, 2], qkv_format="thd", is_pipeline_first_stage=True)
    other = pack([geometry, None], [5, 2], qkv_format="thd", is_pipeline_first_stage=False)
    assert torch.equal(first["pixel_values"], pixels)
    assert first["image_layout"] == other["image_layout"] == (((1, 2, 4),), ())
    assert "pixel_values" not in other
    args.multimodal_keys = None
    provider.configure_runtime(args)
    assert not provider.relax_is_multimodal and not args.is_vl_model
    assert args.multimodal_input_packer_path is None
    assert not args.first_stage_only_mm_fields
    args.multimodal_keys = {"video": "videos"}
    with pytest.raises(ValueError, match="image inputs only"):
        provider.configure_runtime(args)


@pytest.mark.parametrize("first", [True, False])
def test_hy4_placeholder_check_on_each_pipeline_stage(first):
    cfg = SimpleNamespace(num_hidden_layers=2, hidden_size=3, hc_mult=4, vocab_size=12, image_token_id=9)
    # Empty layer ranges isolate the pipeline input and the feature replacement.
    start = 0 if first else 1
    stage = Stage(cfg, start, start)
    ids = torch.tensor([[2, 9, 9, 9, 3, 1, 1]])
    features = torch.arange(9).float().reshape(3, 3)
    incoming = torch.zeros(7, 1, 12)
    kwargs = dict(image_features=features) if first else dict(incoming=incoming)
    y = stage(ids, (5, 2), image_layout=(((1, 2, 4),), ()), **kwargs)
    if first:
        torch.testing.assert_close(y[1:4].reshape(3, 4, 3), features[:, None].expand(-1, 4, -1))
    else:
        torch.testing.assert_close(y, incoming)
    for bad in ((), (((0, 2, 4),), ())):
        with pytest.raises(RuntimeError, match="image placeholders"):
            stage(ids, (5, 2), image_layout=bad, **kwargs)
    stage(torch.ones_like(ids), (5, 2), **({} if first else dict(incoming=incoming)))


def test_packed_runtime_uses_native_dispatcher_settings():
    provider = object.__new__(Hy4Provider)
    args = SimpleNamespace(
        context_parallel_size=16,
        moe_token_dispatcher_type="flex",
        moe_flex_dispatcher_backend="deepepv2",
        moe_flex_dispatcher_num_sms=96,
    )
    provider.configure_runtime(args)
    assert args.pack_sft_head and args.global_packed_thd_cp and args.uses_unsplit_forward
    assert provider.dispatch_sms == 96
    args.hy4_record_routes = "record"
    args.hy4_expert_loads = "loads.json"
    with pytest.raises(ValueError, match="calibration"):
        provider.configure_runtime(args)
    args.hy4_record_routes = args.hy4_expert_loads = None
    args.context_parallel_size = 1
    with pytest.raises(ValueError, match="DeepEP"):
        provider.configure_runtime(args)
    args.moe_token_dispatcher_type = "alltoall"
    provider.configure_runtime(args)
    assert provider.dispatch_sms is None and not args.pack_sft_head


@pytest.mark.parametrize("rank", [0, 1, 2, 3])
def test_split_image_features_follow_mirrored_rows(rank):
    from relax.models.hy_v4_flash.doc_cp import ContextPlan

    cfg = SimpleNamespace(num_hidden_layers=2, hidden_size=3, hc_mult=4, vocab_size=12, image_token_id=9)
    stage = Stage(cfg, 0, 0)
    lengths = (16, 8)
    layout = (((5, 4, 4),), ((1, 2, 4),))
    ids = torch.ones(1, 24, dtype=torch.long)
    ids[:, 5:11] = ids[:, 17:20] = 9
    features = torch.arange(27).float().reshape(9, 3)
    # The first image crosses the center, and rank 0 owns no image rows.
    rows = ([0, 1, 14, 15, 16, 23], [2, 3, 12, 13, 17, 22], [4, 5, 10, 11, 18, 21], [6, 7, 8, 9, 19, 20])
    cp = SimpleNamespace(size=lambda: 4, rank=lambda: rank)
    full = stage(ids, lengths, image_layout=layout, image_features=features)
    actual = stage(ids, lengths, image_layout=layout, image_features=features, restore=ContextPlan(lengths, None, cp))
    torch.testing.assert_close(actual, full[rows[rank]])


def test_deepep_fallback_uniform_across_context_replicas(monkeypatch):
    from relax.models.hy_v4_flash.doc_cp import ContextPlan

    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda group: list(group.ranks))
    ep = SimpleNamespace(ranks=range(8))
    for ranks, first in [(range(4), 32768), (range(4, 8), 81920)]:
        cp = SimpleNamespace(ranks=ranks, size=lambda: 4)
        plan = ContextPlan((first, 1024, 1024, 1024), None, cp)
        assert plan.owner_tokens(ep) is None
    shared = SimpleNamespace(ranks=range(16), size=lambda: 16)
    assert ContextPlan((262144,), None, shared).owner_tokens(ep) == [16384] * 8
    assert ContextPlan((1048576,), None, shared).owner_tokens(ep) == [65536] * 8
    bins = [[i] for i in reversed(range(16))]
    plan = ContextPlan(tuple(range(1, 17)), bins, shared)
    assert plan.owner_tokens(SimpleNamespace(ranks=[13, 9])) == [3, 7]
