# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


cache = pytest.importorskip("sglang.srt.multimodal.cache.preprocess_cache")


def test_cached_image_slices_only_charge_their_own_storage():
    from sglang.srt.multimodal.media_artifacts.image_patches import ImagePatchArtifact

    batch = torch.arange(4 * 4096, dtype=torch.float32).view(4, -1)
    images = cache.MultimodalPreprocessCache(max_size_bytes=batch.nbytes + 4096)
    for i, feature in enumerate(batch):
        key = f"sha256:{i:064x}"
        entry = SimpleNamespace(content_digest=key, artifact_key=key)
        artifact = ImagePatchArtifact.from_patches(entry, feature, 1, {})
        assert torch.equal(artifact.feature, feature)
        assert artifact.feature.untyped_storage().nbytes() == feature.nbytes
        assert images.put(i, artifact)
    assert len(images) == len(batch)


@pytest.mark.parametrize("use_ray", [True, False])
async def test_cached_features_only_share_descriptors_with_local_workers(monkeypatch, use_ray):
    from sglang.srt.multimodal.transport import feature_transport, shared_image

    monkeypatch.setenv("SGLANG_USE_PICKLE_IPC", "1")
    monkeypatch.setenv("SGLANG_MM_INLINE_IPC", "1")
    monkeypatch.setattr(feature_transport, "get_device", lambda: SimpleNamespace(use_ray=use_ray))
    monkeypatch.setattr(feature_transport, "get_serving", lambda: SimpleNamespace(tokenizer_worker_num=1))
    monkeypatch.setattr(feature_transport, "get_disagg", lambda: SimpleNamespace(language_only=False))
    transport = feature_transport.MultimodalFeatureTransport("cpu", base_gpu_id=0, skip_mm_pool=True)
    artifacts = [object()]
    share = Mock(return_value=artifacts)
    monkeypatch.setattr(shared_image, "share_artifacts", share)
    assert await transport.prepare_image_artifacts_for_cache(artifacts, 1024) is artifacts
    if use_ray:
        share.assert_not_called()
    else:
        share.assert_called_once_with(artifacts, 1024)
