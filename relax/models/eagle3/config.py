# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""EAGLE-3 draft model configuration.

The configuration mirrors the fields consumed by SGLang's EAGLE3 worker so an
exported draft asset can be loaded without translation. Relax keeps the draft
single-layer in the first implementation and rejects unsupported variants at
construction time instead of silently degrading.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


_ARCHITECTURES = ("LlamaForCausalLMEagle3",)
_SUPPORTED_ACTIVATIONS = frozenset({"silu"})


def _resolve_rope_theta(config: dict[str, Any], default: float = 1_000_000.0) -> float:
    value = config.get("rope_theta")
    if value is None:
        for nested_key in ("rope_parameters", "rope_scaling"):
            nested = config.get(nested_key)
            if isinstance(nested, dict) and nested.get("rope_theta") is not None:
                value = nested["rope_theta"]
                break
    return float(value) if value is not None else default


def _positive(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"Eagle3DraftConfig.{name} must be a positive int, got {value!r}")
    return value


def _non_negative(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"Eagle3DraftConfig.{name} must be a non-negative int, got {value!r}")
    return value


def default_eagle3_aux_layer_ids(num_layers: int) -> tuple[int, ...]:
    """Return the default EAGLE-3 auxiliary capture layers for ``num_layers``.

    Matches the reference heuristic ``[1, num_layers // 2 - 1, num_layers - 4]``
    and fails when the heuristic would produce duplicate or out-of-range layers
    (small targets must pass explicit layer ids).
    """

    _positive("num_layers", num_layers)
    layers = (1, num_layers // 2 - 1, num_layers - 4)
    validate_target_layer_ids(layers, num_layers)
    return layers


def validate_target_layer_ids(layer_ids: tuple[int, ...], num_layers: int | None = None) -> None:
    if not layer_ids:
        raise ValueError("target_layer_ids must contain at least one layer")
    for layer_id in layer_ids:
        # ``layer_id`` is 0-based and must not include the final layer: EAGLE-3
        # captures intermediate hidden states, while HuggingFace exposes the
        # final-normed LM-head input as ``hidden_states[-1]`` and SGLang only
        # captures layers ``0 .. num_layers - 2``.
        _non_negative("target_layer_ids", layer_id)
        if num_layers is not None and layer_id >= num_layers - 1:
            raise ValueError(
                f"target_layer_ids contains {layer_id}, but intermediate capture layers must be "
                f"< {num_layers - 1} for a target with {num_layers} layers"
            )
    if len(set(layer_ids)) != len(layer_ids):
        raise ValueError(f"target_layer_ids must be unique, got {layer_ids!r}")
    if any(second <= first for first, second in zip(layer_ids, layer_ids[1:], strict=False)):
        raise ValueError(
            f"target_layer_ids must be strictly increasing to match SGLang capture order, got {layer_ids!r}"
        )


@dataclass(frozen=True)
class Eagle3DraftConfig:
    """Static description of one EAGLE-3 draft model."""

    hidden_size: int
    target_hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    target_layer_ids: tuple[int, ...]
    num_aux_hidden_states: int
    target_num_hidden_layers: int | None = None
    num_hidden_layers: int = 1
    max_position_embeddings: int = 40960
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    pad_token_id: int = 0
    draft_vocab_size: int | None = None
    fc_norm: bool = False
    norm_output: bool = False
    tie_word_embeddings: bool = False
    hidden_act: str = "silu"

    def __post_init__(self) -> None:
        for name in (
            "hidden_size",
            "target_hidden_size",
            "intermediate_size",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "vocab_size",
            "max_position_embeddings",
        ):
            _positive(name, getattr(self, name))
        _non_negative("pad_token_id", self.pad_token_id)
        if isinstance(self.num_hidden_layers, bool) or not isinstance(self.num_hidden_layers, int):
            raise ValueError(f"num_hidden_layers must be an int, got {self.num_hidden_layers!r}")
        if self.num_hidden_layers != 1:
            raise ValueError(
                f"EAGLE-3 draft supports exactly one physical layer, got num_hidden_layers={self.num_hidden_layers}"
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                "num_attention_heads must be divisible by num_key_value_heads, "
                f"got {self.num_attention_heads} and {self.num_key_value_heads}"
            )
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {self.head_dim}")
        if self.hidden_act not in _SUPPORTED_ACTIVATIONS:
            raise ValueError(
                f"Unsupported hidden_act={self.hidden_act!r}; expected one of {sorted(_SUPPORTED_ACTIVATIONS)}"
            )
        if self.rms_norm_eps <= 0:
            raise ValueError(f"rms_norm_eps must be positive, got {self.rms_norm_eps!r}")
        if self.rope_theta <= 0:
            raise ValueError(f"rope_theta must be positive, got {self.rope_theta!r}")
        if self.tie_word_embeddings:
            raise NotImplementedError(
                "EAGLE-3 draft does not support tied embeddings in this implementation; keep tie_word_embeddings=false"
            )
        _positive("num_aux_hidden_states", self.num_aux_hidden_states)
        if self.target_num_hidden_layers is not None:
            _positive("target_num_hidden_layers", self.target_num_hidden_layers)
        validate_target_layer_ids(self.target_layer_ids, self.target_num_hidden_layers)
        if len(self.target_layer_ids) != self.num_aux_hidden_states:
            raise ValueError(
                "len(target_layer_ids) must equal num_aux_hidden_states, "
                f"got {len(self.target_layer_ids)} and {self.num_aux_hidden_states}"
            )
        if self.num_aux_hidden_states * self.target_hidden_size == self.hidden_size:
            raise NotImplementedError(
                "EAGLE-3 draft requires the auxiliary feature width to differ from hidden_size; "
                "SGLang's loader otherwise skips fc when aux feature dim equals token embedding dim"
            )
        draft_vocab_size = self.vocab_size if self.draft_vocab_size is None else self.draft_vocab_size
        _positive("draft_vocab_size", draft_vocab_size)
        if draft_vocab_size != self.vocab_size:
            raise NotImplementedError(
                "Pruned EAGLE-3 draft vocabulary is not supported yet; "
                f"draft_vocab_size={draft_vocab_size} must equal vocab_size={self.vocab_size}"
            )
        object.__setattr__(self, "draft_vocab_size", draft_vocab_size)
        object.__setattr__(self, "target_layer_ids", tuple(self.target_layer_ids))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Eagle3DraftConfig:
        if not isinstance(data, dict):
            raise ValueError(f"Draft config must be a mapping, got {type(data).__name__}")
        if "hidden_size" not in data or "vocab_size" not in data:
            raise ValueError("Draft config is missing hidden_size or vocab_size")
        num_heads = data.get("num_attention_heads")
        if num_heads is None:
            raise ValueError("Draft config is missing num_attention_heads")
        head_dim = data.get("head_dim")
        if head_dim is None:
            hidden_size = data["hidden_size"]
            if hidden_size % num_heads != 0:
                raise ValueError("head_dim is required when hidden_size is not divisible by num_attention_heads")
            head_dim = hidden_size // num_heads
        layer_ids = data.get("target_layer_ids")
        if layer_ids is None:
            eagle_config = data.get("eagle_config") or {}
            layer_ids = eagle_config.get("eagle_aux_hidden_state_layer_ids")
        if layer_ids is None:
            raise ValueError("Draft config is missing target_layer_ids")
        layer_ids = tuple(int(layer_id) for layer_id in layer_ids)
        num_aux = data.get("num_aux_hidden_states")
        if num_aux is None:
            num_aux = len(layer_ids)
        return cls(
            hidden_size=int(data["hidden_size"]),
            target_hidden_size=int(data.get("target_hidden_size", data["hidden_size"])),
            intermediate_size=int(data.get("intermediate_size", data["hidden_size"] * 4)),
            num_attention_heads=int(num_heads),
            num_key_value_heads=int(data.get("num_key_value_heads", num_heads)),
            head_dim=int(head_dim),
            vocab_size=int(data["vocab_size"]),
            target_layer_ids=layer_ids,
            num_aux_hidden_states=int(num_aux),
            target_num_hidden_layers=(
                int(data["target_num_hidden_layers"]) if data.get("target_num_hidden_layers") is not None else None
            ),
            num_hidden_layers=int(data.get("num_hidden_layers", 1)),
            max_position_embeddings=int(data.get("max_position_embeddings", 40960)),
            rms_norm_eps=float(data.get("rms_norm_eps", 1e-6)),
            rope_theta=_resolve_rope_theta(data),
            pad_token_id=(int(data["pad_token_id"]) if data.get("pad_token_id") is not None else 0),
            draft_vocab_size=(int(data["draft_vocab_size"]) if data.get("draft_vocab_size") is not None else None),
            fc_norm=bool(data.get("fc_norm", False)),
            norm_output=bool(data.get("norm_output", False)),
            tie_word_embeddings=bool(data.get("tie_word_embeddings", False)),
            hidden_act=str(data.get("hidden_act", "silu")),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> Eagle3DraftConfig:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def from_target_checkpoint(
        cls,
        checkpoint_dir: str | Path,
        target_layer_ids: tuple[int, ...] | list[int] | None = None,
    ) -> Eagle3DraftConfig:
        """Derive a single-layer EAGLE-3 draft config from a target HF checkpoint.

        Only ``config.json`` is read, so this stays lightweight and does not
        require loading model weights.
        """

        config_path = Path(checkpoint_dir) / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"Target checkpoint is missing config.json: {checkpoint_dir}")
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        text_config = raw.get("text_config")
        config = text_config if isinstance(text_config, dict) else raw
        num_layers = config.get("num_hidden_layers")
        if num_layers is None:
            raise ValueError(f"Target config.json has no num_hidden_layers: {config_path}")
        num_layers = int(num_layers)
        layer_ids = (
            tuple(int(layer_id) for layer_id in target_layer_ids)
            if target_layer_ids is not None
            else default_eagle3_aux_layer_ids(num_layers)
        )
        validate_target_layer_ids(layer_ids, num_layers)
        pad_token_id = raw.get("pad_token_id")
        if pad_token_id is None:
            pad_token_id = config.get("pad_token_id")
        data: dict[str, Any] = {
            "hidden_size": int(config["hidden_size"]),
            "target_hidden_size": int(config["hidden_size"]),
            "intermediate_size": int(config.get("intermediate_size", config["hidden_size"] * 4)),
            "num_attention_heads": int(config["num_attention_heads"]),
            "num_key_value_heads": int(config.get("num_key_value_heads", config["num_attention_heads"])),
            "vocab_size": int(config["vocab_size"]),
            "max_position_embeddings": int(config.get("max_position_embeddings", 40960)),
            "rms_norm_eps": float(config.get("rms_norm_eps", 1e-6)),
            "rope_theta": _resolve_rope_theta(config),
            "pad_token_id": int(pad_token_id) if pad_token_id is not None else 0,
            "hidden_act": str(config.get("hidden_act", "silu")),
            "tie_word_embeddings": False,
            "target_layer_ids": layer_ids,
            "num_aux_hidden_states": len(layer_ids),
            "target_num_hidden_layers": num_layers,
        }
        if config.get("head_dim") is not None:
            data["head_dim"] = int(config["head_dim"])
        return cls.from_dict(data)

    def to_dict(self) -> dict[str, Any]:
        return {
            "architectures": list(_ARCHITECTURES),
            "model_type": "llama",
            "hidden_size": self.hidden_size,
            "target_hidden_size": self.target_hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "vocab_size": self.vocab_size,
            "draft_vocab_size": self.draft_vocab_size,
            "target_layer_ids": list(self.target_layer_ids),
            "num_aux_hidden_states": self.num_aux_hidden_states,
            "num_target_layers": self.num_aux_hidden_states,
            "target_num_hidden_layers": self.target_num_hidden_layers,
            "eagle_config": {
                "use_aux_hidden_state": True,
                "eagle_aux_hidden_state_layer_ids": list(self.target_layer_ids),
            },
            "max_position_embeddings": self.max_position_embeddings,
            "rms_norm_eps": self.rms_norm_eps,
            "rope_theta": self.rope_theta,
            "pad_token_id": self.pad_token_id,
            "hidden_act": self.hidden_act,
            "fc_norm": self.fc_norm,
            "norm_output": self.norm_output,
            "tie_word_embeddings": self.tie_word_embeddings,
            "attention_bias": False,
            "attention_dropout": 0.0,
            "use_cache": True,
        }

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
