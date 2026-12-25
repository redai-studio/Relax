# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise resource ownership of the installed SFT prefetch classes."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from relax.backends.megatron.actor import MegatronTrainRayActor
from relax.engine.sft.image_prefetch import SFTImagePrefetch


@pytest.fixture
def helper():
    return SFTImagePrefetch(SimpleNamespace(), Mock())


def test_shutdown_cleans_pool_created_by_finishing_fetch(helper):
    shutdown = MegatronTrainRayActor._shutdown_sft_train_prefetch
    pool = Mock()
    future = Mock()

    def finish_fetch(**kwargs):
        assert kwargs == {"wait": True, "cancel_futures": True}
        future.cancel.assert_called_once_with()
        # A fetch already running cannot be cancelled and may still create
        # the lazy processor pool and publish its image features while joined.
        helper.pool = pool
        helper.features[7] = [object()]

    executor = Mock()
    executor.shutdown.side_effect = finish_fetch
    actor = SimpleNamespace(
        _sft_train_prefetch=future,
        _sft_train_prefetch_cancel=None,
        _sft_train_prefetch_rollout_id=7,
        _sft_train_prefetch_executor=executor,
        _sft_image_prefetch=helper,
    )
    shutdown(actor)

    pool.shutdown.assert_called_once_with(wait=True)
    assert helper.pool is None
    assert helper.features == {}
    shutdown(actor)
    pool.shutdown.assert_called_once_with(wait=True)
    assert actor._sft_train_prefetch is None
    assert actor._sft_train_prefetch_rollout_id is None
    assert actor._sft_train_prefetch_executor is None


def test_close_is_idempotent_and_can_release_later_eval_pool(helper):
    first, second = Mock(), Mock()
    helper.pool = first
    helper.close()
    helper.close()
    # Eval may rebuild synchronously after the last train prefetch shuts down.
    helper.pool = second
    helper.features[9] = [object()]
    helper.close()
    first.shutdown.assert_called_once_with(wait=True)
    second.shutdown.assert_called_once_with(wait=True)
    assert helper.features == {}


def test_discard_only_releases_the_completed_stale_batch(helper):
    current = [object()]
    helper.features = {4: [object()], 5: current}
    helper.discard(4)
    helper.discard(4)
    assert helper.features == {5: current}
