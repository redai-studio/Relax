# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Model-source descriptors and optional provider registration."""

import os
import re
from argparse import Namespace
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelSource:
    """Serializable description of where a model comes from."""

    uri: str
    endpoint: str | None = None
    credential_mode: str = "default"
    addressing_style: str = "auto"
    provider_name: str = "cli"

    def __post_init__(self) -> None:
        if not self.uri:
            raise ValueError("ModelSource.uri must be non-empty")
        if self.credential_mode not in {"default", "placeholder"}:
            raise ValueError(f"Unsupported model credential mode: {self.credential_mode!r}")
        if self.addressing_style not in {"auto", "path"}:
            raise ValueError(f"Unsupported model addressing style: {self.addressing_style!r}")


@dataclass(frozen=True)
class LocalModel:
    """Node-local view of a model source."""

    source: ModelSource
    path: str
    completeness: str


@dataclass(frozen=True)
class SGLangLoadPlan:
    """Resolved model path and load format for one SGLang engine group."""

    model_path: str
    load_format: str
    source: ModelSource


ModelSourceProvider = Callable[[Sequence[str]], ModelSource | None]

_PROVIDERS: dict[str, ModelSourceProvider] = {}
_FROZEN = False
_MODEL_URI_PREFIX = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")


def is_model_uri(path: str) -> bool:
    """Return whether a model path has a hierarchical URI-shaped prefix."""
    return _MODEL_URI_PREFIX.match(path) is not None


def normalize_model_path(path: str) -> str:
    """Normalize local path spelling without rewriting model URIs."""
    return path if is_model_uri(path) else os.path.normpath(path)


def model_source_path_aliases(args: Namespace, source_uri: str) -> set[str]:
    """Return non-empty paths that identified a model before localization."""
    original_hf_checkpoint = getattr(args, "_model_source_original_hf_checkpoint", None)
    return {normalize_model_path(path) for path in (source_uri, original_hf_checkpoint) if path}


def is_model_source_alias(args: Namespace, path: str | None) -> bool:
    """Check whether a path identified the model before localization."""
    source = getattr(args, "model_source", None)
    return bool(
        path and source is not None and normalize_model_path(path) in model_source_path_aliases(args, source.uri)
    )


def is_megatron_checkpoint(path: str | Path) -> bool:
    path = Path(path)
    if (path / "latest_checkpointed_iteration.txt").is_file():
        return True
    if not re.fullmatch(r"iter_\d{7}", path.name):
        return False

    # HF exports use the same iteration names. Native format evidence takes
    # precedence over HF config files, including for incomplete checkpoints:
    # let the native loader report corruption instead of falling back to HF.
    if (path / "metadata.json").is_file() or (path / ".metadata").is_file():
        return True
    if any(candidate.is_file() for candidate in path.glob("mp_rank_*/model_optim_rng.pt")):
        return True
    # Preserve the legacy route/error behavior for unknown iteration contents.
    return not _is_hf_checkpoint(path)


def _is_hf_checkpoint(path: str | Path) -> bool:
    return (Path(path) / "config.json").is_file()


def _select_hf_load_source(args: Namespace, load_path: str | None) -> str:
    """Choose an HF source after Megatron resume has been ruled out."""
    # Prefer ref_load (if it's an HF dir) over hf_checkpoint on fallback. INT4 QAT
    # runs set --hf-checkpoint to a compressed-tensors packed dir that the bridge
    # cannot read; --ref-load points at the BF16 HF dir that it can. Mirrors the
    # `args.load = args.ref_load or args.hf_checkpoint` remap in arguments.py.
    if load_path is not None:
        return args.hf_checkpoint if is_model_source_alias(args, load_path) else load_path
    if args.ref_load and _is_hf_checkpoint(args.ref_load):
        return args.ref_load
    return args.hf_checkpoint


def resolve_actor_hf_source(args: Namespace) -> str | None:
    """Return the actor's initial HF source, or None for a native Megatron checkpoint."""
    # An explicit Megatron step does not require a latest-iteration tracker.
    if getattr(args, "ckpt_step", None) or (args.load and is_megatron_checkpoint(args.load)):
        return None
    load_path = args.load if args.load and _is_hf_checkpoint(args.load) else None
    return _select_hf_load_source(args, load_path)


def register_model_source_provider(name: str, provider: ModelSourceProvider) -> None:
    """Register a provider before the first model-source resolution."""
    global _FROZEN

    if _FROZEN:
        raise RuntimeError(f"Model source provider registry is frozen; cannot register {name!r}")
    if not name:
        raise ValueError("Model source provider name must be non-empty")
    existing = _PROVIDERS.get(name)
    if existing is provider:
        return
    if existing is not None:
        raise RuntimeError(f"Model source provider {name!r} is already registered")
    _PROVIDERS[name] = provider


def resolve_model_source(argv: Sequence[str]) -> ModelSource | None:
    """Resolve exactly one optional provider result and freeze registration."""
    global _FROZEN

    _FROZEN = True
    resolved: list[tuple[str, ModelSource]] = []
    for name in sorted(_PROVIDERS):
        try:
            source = _PROVIDERS[name](tuple(argv))
            if source is not None and not isinstance(source, ModelSource):
                raise TypeError(f"expected ModelSource or None, got {type(source).__name__}")
        except Exception as exc:
            raise RuntimeError(f"Model source provider {name!r} failed: {exc}") from exc
        if source is not None:
            resolved.append((name, source))
    if len(resolved) > 1:
        names = ", ".join(name for name, _ in resolved)
        raise RuntimeError(f"Multiple model source providers matched: {names}")
    if not resolved:
        return None
    name, source = resolved[0]
    if source.provider_name != name:
        source = ModelSource(
            uri=source.uri,
            endpoint=source.endpoint,
            credential_mode=source.credential_mode,
            addressing_style=source.addressing_style,
            provider_name=name,
        )
    return source
