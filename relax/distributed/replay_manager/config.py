# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""One delivery configuration; references and compression are separate
choices."""

import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from relax.utils.env import Envs

from .ref_data import FIELDS, REFERENCE_FIELD


@dataclass(frozen=True)
class ReplayConfig:
    """Transport and bounded storage policy; independent of model
    parallelism."""

    delivery: Literal["full", "reference"] = "full"
    compression: Literal["none"] = "none"
    run_id: str = ""
    capacity_bytes: int = 16 << 30
    chunk_rows: int = 1024
    publication_bytes: int = 64 << 20
    materialization_bytes: int = 256 << 20

    def __post_init__(self) -> None:
        if self.delivery not in {"full", "reference"}:
            raise ValueError(f"Unsupported replay delivery: {self.delivery}")
        if self.compression != "none":
            raise ValueError("Replay compression is not implemented; use 'none'")
        if min(self.capacity_bytes, self.chunk_rows, self.publication_bytes) <= 0 or self.materialization_bytes < 0:
            raise ValueError(
                "Replay capacity/chunk/publication limits must be positive; materialization budget nonnegative"
            )

    @classmethod
    def from_env(cls) -> "ReplayConfig":
        return cls(
            delivery="reference" if references_enabled() else "full",
            run_id=Envs.RELAX_REPLAY_RUN_ID,
            capacity_bytes=Envs.RELAX_REPLAY_CAPACITY_MB << 20,
        )

    def fields(self, fields: Sequence[str], *, kinds: Iterable[str] = ()) -> list[str]:
        from relax.utils.sampling_mask import SAMPLING_MASK_FIELDS

        replay = [FIELDS[kind] for kind in sorted(kinds)]
        result = list(dict.fromkeys([*fields, *replay]))
        if self.delivery == "reference":
            managed = set(FIELDS.values()).union(SAMPLING_MASK_FIELDS)
            has_replay = bool(managed.intersection(result))
            result = [field for field in result if field not in managed]
            if has_replay and REFERENCE_FIELD not in result:
                result.append(REFERENCE_FIELD)
        elif FIELDS["sampling"] in result:
            result = list(
                dict.fromkeys(
                    f for key in result for f in (SAMPLING_MASK_FIELDS if key == FIELDS["sampling"] else (key,))
                )
            )
        return result


def references_enabled() -> bool:
    return Envs.RELAX_REPLAY_REFERENCES


def reference_environment() -> dict[str, str]:
    names = ("RELAX_REPLAY_REFERENCES", "RELAX_REPLAY_RUN_ID", "RELAX_REPLAY_CAPACITY_MB")
    return {name: os.environ[name] for name in names if name in os.environ}


def rollout_kinds(args: Any) -> frozenset[str]:
    from .mm_cache_policy import uses_rollout_mm_reference_replay

    kinds = {
        kind
        for kind, flag in (
            ("sampling", "use_rollout_sampling_replay"),
            ("moe", "use_rollout_routing_replay"),
        )
        if getattr(args, flag, False)
    }
    if uses_rollout_mm_reference_replay(args):
        kinds.add("mm_embedding")
    return frozenset(kinds)


def _supports_reference_training(args: Any, kinds: frozenset[str]) -> bool:
    if args.train_backend != "megatron":
        return False
    if args.fully_async or args.hybrid:
        return kinds.issubset({"moe", "mm_embedding", "sampling"})
    return args.colocate


def _r3_unsupported_layout(args: Any) -> str | None:
    if args.qkv_format != "thd":
        return "QKV layouts other than packed THD"
    if getattr(args, "dynamic_context_parallel", False):
        return "dynamic context parallelism"
    if getattr(args, "overlap_moe_expert_parallel_comm", False):
        return "combined 1F1B MoE overlap"
    return None


def default_reference_delivery(args: Any) -> bool:
    """Select reference delivery for online route or sampling replay when the
    user leaves it unset."""
    from relax.engine.sft.runtime import is_offline_mode

    kinds = rollout_kinds(args)
    return (
        bool(kinds & {"moe", "sampling"})
        and not os.environ.get("RELAX_REPLAY_REFERENCES", "").strip()
        and _supports_reference_training(args, kinds)
        and _r3_unsupported_layout(args) is None
        and not is_offline_mode(args)
        and not args.debug_train_only
        and args.load_debug_rollout_data is None
        and not args.load_forge_rollout_data
        and args.rollout_function_path
        in {"relax.engine.rollout.sglang_rollout.generate_rollout", "relax.agentic.rollout.generate_rollout"}
        and not args.custom_generate_function_path
        and not args.custom_convert_samples_to_train_data_path
        and (args.rollout_external or getattr(args, "sglang_pp_size", 1) == 1)
    )


def validate_reference_training(args: Any) -> None:
    """Reject deployment paths whose reference consumers are not wired."""
    kinds = rollout_kinds(args)
    if not references_enabled():
        if "moe" in kinds and args.fully_async and not args.hybrid:
            if (layout := _r3_unsupported_layout(args)) is not None:
                raise ValueError(f"Fully async R3 does not support {layout}")
        return
    if not kinds:
        return
    if args.load_debug_rollout_data is not None:
        raise ValueError(
            "--load-debug-rollout-data cannot restore live replay references. "
            "For a dump containing full routes, set RELAX_REPLAY_REFERENCES=0 "
            "and disable --use-rollout-mm-embedding-replay."
        )
    if not _supports_reference_training(args, kinds):
        raise ValueError(
            "Reference replay requires colocated Megatron training, or hybrid/fully-async Megatron for route, sampling and frozen visual embedding replay"
        )
    if "moe" in kinds and (layout := _r3_unsupported_layout(args)) is not None:
        raise ValueError(f"Reference R3 does not support {layout}")


def replay_fields(fields: list[str], *, kinds: Iterable[str] = ()) -> list[str]:
    return ReplayConfig.from_env().fields(fields, kinds=kinds)


if TYPE_CHECKING:
    from .storage import TQReplayStorage


def get_store(config: ReplayConfig) -> "TQReplayStorage":
    from .storage import TQReplayStorage

    if config.delivery != "reference":
        raise RuntimeError("Full replay delivery does not use a body store")
    return TQReplayStorage(config)
