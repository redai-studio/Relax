# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Validate QSA community backend selection and native CPU fallback."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from megatron.core.transformer.experimental_attention_variant import qsa

from relax.models.qwen3_8 import qsa_community


ENV = "RELAX_QWEN38_QSA_COMMUNITY_BACKEND"


@pytest.mark.parametrize("backend", ["pr7553", "tilelang7060", "unknown"])
def test_removed_community_backends_fail_with_migration_hint(monkeypatch, backend):
    monkeypatch.setenv(ENV, backend)
    with pytest.raises(ValueError, match="only 'mixed' is retained") as error:
        qsa_community.validate_backend()
    assert "Clear RELAX_QWEN38_QSA_COMMUNITY_BACKEND" in str(error.value)


@pytest.mark.parametrize("sparse_backend", [None, "id_sparse", "flex", "dense_masked"])
def test_mixed_validation_keeps_native_selected_id_contract(monkeypatch, sparse_backend):
    monkeypatch.setenv(ENV, "mixed")
    monkeypatch.delenv("MCORE_QSA_SPARSE_BACKEND", raising=False)
    if sparse_backend is not None:
        monkeypatch.setenv("MCORE_QSA_SPARSE_BACKEND", sparse_backend)
    if sparse_backend in (None, "id_sparse"):
        qsa_community.validate_backend()
    else:
        with pytest.raises(ValueError, match="requires MCORE_QSA_SPARSE_BACKEND=id_sparse"):
            qsa_community.validate_backend()


@pytest.mark.parametrize("selected_ids", [None, object()])
def test_native_fallback_keeps_original_arguments(monkeypatch, selected_ids):
    native = Mock(return_value="native")
    monkeypatch.setattr(qsa.QSACoreAttention, "_relax_native_id_sparse_forward", native)
    owner, selection = object(), SimpleNamespace(selected_ids=selected_ids)
    query, key, value = (torch.zeros(5, 1, 256) for _ in range(3))
    assert qsa_community._community_id_sparse_forward(owner, query, key, value, selection, True) == "native"
    native.assert_called_once_with(owner, query, key, value, selection, True)
