# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import pytest

from tests.cpu.backends.megatron.test_model_provider_vpp import _bridge_args, _load_model_provider


@pytest.mark.parametrize("force_sparse", [False, True])
def test_bridge_forwards_qsa_force_sparse(monkeypatch, force_sparse):
    module, provider = _load_model_provider(monkeypatch)
    provider.qsa_force_sparse = not force_sparse

    module.get_model_provider_func(_bridge_args(qsa_force_sparse=force_sparse))

    assert provider.qsa_force_sparse is force_sparse
