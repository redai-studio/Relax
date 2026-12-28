# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations


try:
    from enum import StrEnum
except ImportError:
    # Python 3.10 compatibility
    from enum import Enum

    class StrEnum(str, Enum):
        def __str__(self) -> str:
            return self.value


from argparse import Namespace
from collections.abc import Iterator, Mapping
from importlib import import_module
from typing import Any

from relax.algorithms import ALGORITHM_SPECS, algorithm_needs_critic
from relax.engine.sft.runtime import is_offline_mode


# NOTE(dev): Use StrEnum and keep visiting order with definition order
class ROLES(StrEnum):
    actor: str = "actor"
    critic: str = "critic"
    rollout: str = "rollout"
    advantages: str = "advantages"
    reference: str = "reference"
    actor_fwd: str = "actor_fwd"
    sft: str = "sft"


class ROLES_TRAIN_ONLY(StrEnum):
    actor: str = "actor"


class ROLES_ROLLOUT_ONLY(StrEnum):
    rollout: str = "rollout"


class ROLES_COLOCATE(StrEnum):
    actor: str = "actor"
    critic: str = "critic"
    rollout: str = "rollout"


class ROLES_FSDP_TURBO(StrEnum):
    """Colocate synchronous GRPO roles for fsdp_turbo; SFT uses
    ROLES_SFT_ONLY."""

    actor: str = "actor"
    rollout: str = "rollout"


class ROLES_SFT_ONLY(StrEnum):
    sft: str = "sft"
    actor: str = "actor"


class ROLES_FULLY_ASYNC_ON_POLICY(StrEnum):
    actor: str = "actor"
    critic: str = "critic"
    rollout: str = "rollout"
    advantages: str = "advantages"
    reference: str = "reference"


class ROLES_PPO_COLOCATE(StrEnum):
    actor: str = "actor"
    critic: str = "critic"
    rollout: str = "rollout"


class ROLES_PPO_FULLY_ASYNC(StrEnum):
    actor: str = "actor"
    critic: str = "critic"
    rollout: str = "rollout"
    advantages: str = "advantages"
    reference: str = "reference"
    actor_fwd: str = "actor_fwd"


class ROLES_PPO_FULLY_ASYNC_ON_POLICY(StrEnum):
    actor: str = "actor"
    critic: str = "critic"
    rollout: str = "rollout"
    advantages: str = "advantages"
    reference: str = "reference"


_ROLE_IMPORT_SPECS: dict[ROLES, tuple[str, str]] = {
    ROLES.actor: ("relax.components.actor", "Actor"),
    ROLES.actor_fwd: ("relax.components.actor_fwd", "ActorFwd"),
    ROLES.reference: ("relax.components.actor_fwd", "ActorFwd"),
    ROLES.advantages: ("relax.components.advantages", "Advantages"),
    ROLES.critic: ("relax.components.critic", "Critic"),
    ROLES.rollout: ("relax.components.rollout", "Rollout"),
    ROLES.sft: ("relax.components.sft", "SFT"),
}
_ROLE_CLASS_CACHE: dict[ROLES, Any] = {}


def _load_role_class(role: ROLES) -> Any:
    cls = _ROLE_CLASS_CACHE.get(role)
    if cls is None:
        mod_path, attr = _ROLE_IMPORT_SPECS[role]
        cls = getattr(import_module(mod_path), attr)
        _ROLE_CLASS_CACHE[role] = cls
    return cls


def _rl_role_names(*, needs_critic: bool) -> tuple[ROLES, ...]:
    roles: list[ROLES] = [ROLES.rollout, ROLES.actor]
    if needs_critic:
        roles.append(ROLES.critic)
    roles.extend((ROLES.advantages, ROLES.reference, ROLES.actor_fwd))
    return tuple(roles)


class _LazyRoleMap(Mapping[ROLES, Any]):
    """Role-to-component mapping that defers component imports until lookup."""

    def __init__(self, roles: tuple[ROLES, ...]) -> None:
        self._roles = roles

    def __getitem__(self, key: ROLES) -> Any:
        for role in self._roles:
            if role == key:
                return _load_role_class(role)
        raise KeyError(key)

    def __iter__(self) -> Iterator[ROLES]:
        return iter(self._roles)

    def __len__(self) -> int:
        return len(self._roles)

    def copy(self) -> dict[ROLES, Any]:
        return {role: _load_role_class(role) for role in self._roles}


class _LazyAlgoRegistry(Mapping[str, Mapping[ROLES, Any]]):
    """Mapping of algorithm names to role->component dicts without eager imports."""

    def __init__(self) -> None:
        self._specs: dict[str, tuple[ROLES, ...]] = {
            name: _rl_role_names(needs_critic=spec.needs_critic) for name, spec in ALGORITHM_SPECS.items()
        }
        self._specs["sft"] = (ROLES.sft, ROLES.actor)
        self._overrides: dict[str, Any] = {}

    def __getitem__(self, key: str) -> Any:
        if key in self._overrides:
            return self._overrides[key]
        if key not in self._specs:
            raise KeyError(key)
        return _LazyRoleMap(self._specs[key])

    def __setitem__(self, key: str, value: Any) -> None:
        self._overrides[key] = value

    def __iter__(self) -> Iterator[str]:
        keys = list(self._specs.keys())
        for k in self._overrides:
            if k not in self._specs:
                keys.append(k)
        return iter(keys)

    def __len__(self) -> int:
        return len(set(self._specs) | set(self._overrides))


# NOTE(dev): `ALGOS` keys live in a different namespace from AlgorithmSpec names.
# "sft" is the shared offline role key selected by `loss_type`, not by
# `--advantage-estimator`, so it stays separate from the algorithm registry.
ALGOS: Mapping[str, Any] = _LazyAlgoRegistry()


def process_role(config):
    if config.debug_rollout_only:
        return ROLES_ROLLOUT_ONLY
    if config.debug_train_only:
        return ROLES_TRAIN_ONLY
    if is_offline_mode(config):
        return ROLES_SFT_ONLY
    if getattr(config, "train_backend", "megatron") == "fsdp_turbo":
        # Colocate synchronous GRPO: KL disabled and advantages computed inline.
        return ROLES_FSDP_TURBO
    if algorithm_needs_critic(config):
        if config.fully_async:
            if getattr(config, "true_on_policy_mode", False):
                return ROLES_PPO_FULLY_ASYNC_ON_POLICY
            return ROLES_PPO_FULLY_ASYNC
        return ROLES_PPO_COLOCATE
    if config.hybrid:
        # hybrid mode: actor handles ref/actor_fwd internally
        # via _switch_model, only need actor + rollout services
        return ROLES_COLOCATE
    if config.fully_async:
        if getattr(config, "true_on_policy_mode", False):
            # actor_fwd's log_probs equal the train forward's log_probs in this regime
            # (same weights, deterministic Megatron forward), so we recompute inline.
            return ROLES_FULLY_ASYNC_ON_POLICY
        return ROLES
    else:
        return ROLES_COLOCATE


def resolve_algorithm(config: Namespace) -> dict[str, Any]:
    """Resolve model-independent SFT orchestration for registration and
    restart."""
    from relax.engine.sft.bootstrap import resolve_sft_algo_key
    from relax.engine.sft.runtime import is_i2i_sft

    active_roles = set(process_role(config))
    algo_key = resolve_sft_algo_key(config)
    entry = ALGOS[algo_key]
    if isinstance(entry, _LazyRoleMap):
        algo = {role: _load_role_class(role) for role in entry._roles if role in active_roles}
    else:
        algo = entry.copy()
    if is_i2i_sft(config):
        from relax.components.image_sft import ImageSFT

        algo[ROLES.sft] = ImageSFT
    return algo
