# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise the patched SGLang cache and weight-update lifecycle, using CPU
tensors.

The distributed barrier and model-loader transport are external boundaries. The
cache, bucket handler, session completion and scheduler resume are real
methods.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("sglang")


@pytest.fixture
def lifecycle(monkeypatch):
    from sglang.srt.managers import mm_schedule
    from sglang.srt.managers.scheduler import DisaggregationMode, Scheduler
    from sglang.srt.managers.scheduler_components import weight_updater
    from sglang.srt.mem_cache.multimodal_cache import EmbeddingResult, MultiModalStaticCache

    cache = MultiModalStaticCache(4096)
    monkeypatch.setattr(mm_schedule, "embedding_cache", cache)
    monkeypatch.setattr(torch.distributed, "barrier", lambda **_kwargs: None)
    encoder = torch.nn.Linear(2, 2, bias=False)
    encoder.load_state_dict({"weight": torch.eye(2)})

    def load(*, named_tensors, load_format):
        encoder.load_state_dict(dict(named_tensors))
        return True, "Success"

    runner = SimpleNamespace(
        model=encoder,
        weight_updater=SimpleNamespace(
            begin_weight_update=Mock(),
            end_weight_update=Mock(),
            update_weights_from_tensor=load,
            get_model=lambda: encoder,
        ),
    )
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.wait_for_launched_forward = Mock()
    manager = weight_updater.SchedulerWeightUpdaterManager
    kwargs = {}
    if manager.__dataclass_fields__["tp_cpu_group"].init:
        kwargs["tp_cpu_group"] = object()

        def set_paused(paused):
            scheduler._engine_paused = paused

    else:
        from sglang.srt.managers.scheduler_components.pause_state import PauseState

        parallel = SimpleNamespace(tp_group=SimpleNamespace(cpu_group=object()))
        monkeypatch.setattr(weight_updater, "get_parallel", lambda: parallel)
        scheduler.pause_state = PauseState()

        def set_paused(paused):
            if paused:
                scheduler.pause_state.pause()
            else:
                scheduler.pause_state.resume()

    set_paused(True)
    scheduler.disaggregation_mode = DisaggregationMode.NULL
    scheduler.record_weight_version_change = Mock()
    updater = manager(
        tp_worker=SimpleNamespace(
            weight_update_runners=lambda: [("target", runner)], deserialize_own_rank=lambda tensors: tensors
        ),
        draft_worker=None,
        **kwargs,
        memory_saver_adapter=None,
        flush_cache=Mock(return_value=True),
        is_fully_idle=lambda **_kwargs: True,
        scheduler=scheduler,
    )
    scheduler.weight_updater = updater

    def image():
        cached = cache.get_single("same-image")
        if cached is None:
            with torch.no_grad():
                cached = EmbeddingResult(embedding=encoder(torch.tensor([[1.0, 2.0]])))
            assert cache.set("same-image", cached)
        return cached.embedding

    def update(scale):
        result = updater.update_weights_from_tensor(
            SimpleNamespace(
                serialized_named_tensors=[("weight", torch.eye(2) * scale)],
                selector="target",
                load_format=None,
                flush_cache=False,
                torch_empty_cache=False,
                weight_version=None,
            )
        )
        assert result.success

    return SimpleNamespace(
        cache=cache,
        image=image,
        update=update,
        scheduler=scheduler,
        updater=updater,
        encoder=encoder,
        set_paused=set_paused,
    )


@pytest.mark.parametrize("explicit_session", [False, True])
def test_weight_update_invalidates_vision_features_at_publish(lifecycle, explicit_session):
    s = lifecycle
    # KV may be offloaded during a colocated update. Clearing embeddings must
    # not depend on touching an unmapped KV pool or on a supplied version label.
    s.updater.offload_tags.add("kv_cache")
    for scale in (2, 3):
        s.set_paused(True)
        warm = s.image()
        if explicit_session:
            assert s.updater.begin_weight_update(SimpleNamespace(selector="target")).success
        s.update(scale - 0.5)
        s.update(scale)
        assert s.image() is warm, "Do not clear once per bucket"
        if explicit_session:
            assert s.updater.end_weight_update(SimpleNamespace()).success
            assert len(s.cache) == 0
        s.scheduler.continue_generation(SimpleNamespace(torch_empty_cache=False))
        assert len(s.cache) == 0
        assert s.cache.current_size == 0
        fresh = s.image()
        torch.testing.assert_close(fresh, torch.tensor([[scale, 2 * scale]], dtype=torch.float32), rtol=0, atol=0)
        assert s.image() is fresh, "Same-version image reuse must remain enabled"
        s.set_paused(True)
        s.scheduler.continue_generation(SimpleNamespace(torch_empty_cache=False))
        assert s.image() is fresh, "A pause without a weight write must preserve the cache"
    s.updater.flush_cache.assert_not_called()


def test_weight_update_direct_transfer_invalidates_without_bucket_callback(lifecycle):
    s = lifecycle
    s.image()
    assert s.updater.begin_weight_update(SimpleNamespace(selector="target")).success
    # Models using direct transfer receive their bytes outside the bucket API.
    s.encoder.load_state_dict({"weight": torch.eye(2) * 4})
    assert s.updater.end_weight_update(SimpleNamespace()).success
    assert len(s.cache) == 0
    torch.testing.assert_close(s.image(), torch.tensor([[4.0, 8.0]]), rtol=0, atol=0)


def test_unpaused_weight_update_invalidates_before_next_request(lifecycle):
    s = lifecycle
    s.image()
    s.set_paused(False)
    s.update(5)
    assert len(s.cache) == 0
    torch.testing.assert_close(s.image(), torch.tensor([[5.0, 10.0]]), rtol=0, atol=0)


def test_text_only_weight_update_does_not_require_vision_cache(lifecycle, monkeypatch):
    from sglang.srt.managers import mm_schedule

    monkeypatch.setattr(mm_schedule, "embedding_cache", None)
    lifecycle.set_paused(False)
    lifecycle.update(2)
