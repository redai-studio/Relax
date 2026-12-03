# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Check registration at the data worker's tokenizer entry point."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from transformers import AutoTokenizer

from relax.models.deepseekv41 import configuration
from relax.utils.data.processing_utils import load_tokenizer


@pytest.fixture
def tokenizer_loader(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any, list[Any]]:
    events: list[Any] = []
    tokenizer = SimpleNamespace(chat_template=None)
    monkeypatch.setattr(configuration, "register_hf_config", lambda: events.append(("register",)))

    def from_pretrained(name_or_path: str, **kwargs: Any) -> Any:
        events.append(("tokenizer", name_or_path, kwargs))
        return tokenizer

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", from_pretrained)
    return load_tokenizer, tokenizer, events


@pytest.mark.parametrize("model_type", ["deepseek_v41", "deepseek_v41_text", "qwen2", None])
def test_load_tokenizer_registers_only_v41_before_auto_tokenizer_and_preserves_kwargs(
    tokenizer_loader: tuple[Any, Any, list[Any]], tmp_path: Path, model_type: str | None
) -> None:
    load, tokenizer, events = tokenizer_loader
    config = {"model_type": model_type} if model_type is not None else {}
    (tmp_path / "config.json").write_text(json.dumps(config))
    options = {"keep": True}
    kwargs = {"trust_remote_code": True, "use_fast": False, "padding_side": "left", "custom_options": options}

    loaded = load(str(tmp_path), **kwargs)

    assert loaded is tokenizer
    expected_registration = [("register",)] if model_type in ("deepseek_v41", "deepseek_v41_text") else []
    assert events == [*expected_registration, ("tokenizer", str(tmp_path), kwargs)]
    assert events[-1][2]["custom_options"] is options
    assert options == {"keep": True}


def test_load_tokenizer_without_local_config_does_not_register(
    tokenizer_loader: tuple[Any, Any, list[Any]], tmp_path: Path
) -> None:
    load, tokenizer, events = tokenizer_loader

    assert load(str(tmp_path), trust_remote_code=True) is tokenizer

    assert events == [("tokenizer", str(tmp_path), {"trust_remote_code": True})]
