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
