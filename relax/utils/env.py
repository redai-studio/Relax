# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Central registry for every environment variable Relax reads.

Each variable is declared exactly once as an :class:`EnvProperty` descriptor on
:class:`Envs`, and call sites read ``Envs.<NAME>`` instead of touching
``os.environ`` directly. That keeps the name, type and default of every knob in
one place, and lets :func:`validate_env` reject typos and unregistered
variables at startup instead of letting them silently do nothing.
"""

import math
import os
from collections.abc import Iterator, Mapping
from typing import Any, TypeVar


T = TypeVar("T")

# Environment namespaces owned by Relax. Any variable in the environment under
# one of these prefixes must be declared below, otherwise `validate_env` fails.
#
# Only genuinely exclusive prefixes belong here. `GENRM_`, `ROLLOUT_`, `DCS_`
# and `METRICS_` are deliberately absent even though variables under them are
# declared: they are ordinary English words that collide with shell-local
# tuning knobs in scripts/training (`ROLLOUT_BATCH_SIZE`,
# `ROLLOUT_MAX_RESPONSE_LEN`), so claiming them would reject a user's own shell
# exports. Namespaces belonging to third-party components the training stack
# configures (NCCL_, NVTE_, NVSHMEM_, SGLANG_, TQ_, SLURM_, RAY_, CUDA_, ...)
# are excluded for the same reason: we neither own nor can enumerate them.
OWNED_ENV_PREFIXES: tuple[str, ...] = (
    "RELAX_",
    "SLIME_",
)

# Sub-namespaces carved out of the above. `SLIME_SCRIPT_<FIELD>` names are
# generated at runtime by `utils/external/typer_utils.py::dataclass_cli` from
# whatever dataclass a launcher script defines, so they cannot be enumerated
# here even in principle.
IGNORED_ENV_PREFIXES: tuple[str, ...] = ("SLIME_SCRIPT_",)

_TRUE_VALUES = frozenset({"1", "t", "true", "y", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "f", "false", "n", "no", "off"})


# A variable whose name contains one of these has its value masked in
# diagnostics. Substring matching, deliberately over-inclusive: masking a
# non-secret (`RELAX_KERNEL_CACHE_KEY` is a cache identifier, not a
# credential) only costs a line of diagnostic output, while missing a real
# credential writes it to the log verbatim.
_SENSITIVE_ENV_MARKERS: tuple[str, ...] = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "PASSWD", "AUTH")


def mask_if_sensitive(env: str, value: Any) -> Any:
    """Redact credentials so neither a diagnostic dump nor a parse error writes
    one to a log verbatim."""
    name = env.upper()
    if value is None or not any(marker in name for marker in _SENSITIVE_ENV_MARKERS):
        return value
    text = str(value)
    # Only reveal a prefix when the value is long enough that four characters
    # are not most of it.
    return f"{text[:4]}***" if len(text) > 8 else "***"


def _parse_bool(raw: str, env: str) -> bool:
    """Parse a boolean environment value, rejecting anything ambiguous.

    Unlike the lenient ``value in ("1", "true", ...)`` checks this replaces, an
    unrecognized value raises instead of quietly resolving to ``False`` — a
    typo such as ``RELAX_TGD_PROFILE=ture`` should not silently disable the
    feature the operator meant to turn on.
    """
    value = raw.strip().lower()
    if value in _TRUE_VALUES:
        return True
    if value in _FALSE_VALUES:
        return False
    expected = ", ".join(sorted(_TRUE_VALUES | _FALSE_VALUES))
    raise ValueError(f"Invalid boolean for env {env}: {mask_if_sensitive(env, raw)!r} (expected one of: {expected})")


def is_env_set(env: str) -> bool:
    """Whether ``env`` is present with a non-empty value.

    Mirrors :class:`EnvProperty`'s "empty means unset" rule so that call sites
    distinguishing "explicitly configured" from "fell back to the default" stay
    consistent with how the value itself resolves.
    """
    raw = os.environ.get(env)
    return raw is not None and raw.strip() != ""


class EnvProperty:
    """A typed, lazily resolved binding to a single environment variable.

    Resolution is lazy on purpose: several call sites write to ``os.environ``
    and read the value back later in the same process (``LOCAL_RANK`` in
    ``distributed/ray/train_actor.py``), so values must not be frozen at
    import time. An unset *or empty* variable resolves to ``default``; a set but
    unparseable one raises ``ValueError``.

    Set ``propagate=True`` to forward the driver's raw value (including an
    empty string) to Ray workers when present. Defaults stay process-local.

    Bindings are read-only. ``Envs.<NAME> = value`` is rejected by
    :class:`_EnvsMeta`; mutate ``os.environ`` when a value genuinely has to
    change at runtime, so that child processes observe the change too.
    """

    __slots__ = ("_env", "_type", "_default", "propagate")

    def __init__(self, env: str, dtype: type, default: T | None = None, *, propagate: bool = False) -> None:
        self._env = env
        self._type = dtype
        self._default = default
        self.propagate = propagate

    @property
    def env(self) -> str:
        """Name of the backing environment variable."""
        return self._env

    def parse(self, raw: str | None) -> Any:
        """Convert a raw string to the declared type, ``None``/empty meaning
        default."""
        if raw is None or raw.strip() == "":
            return self._default
        if self._type is bool:
            return _parse_bool(raw, self._env)
        try:
            return self._type(raw)
        except Exception as exc:
            raise ValueError(
                f"Invalid value for env {self._env}: {mask_if_sensitive(self._env, raw)!r} "
                f"(expected {self._type.__name__})"
            ) from exc

    def resolve(self) -> Any:
        """Read and convert the current value of the backing variable."""
        return self.parse(os.environ.get(self._env))

    def __get__(self, instance: Any, owner: type) -> Any:
        return self.resolve()


def validate_engram_table_mode(mode: str) -> str:
    if mode not in ("mmap", "preload", "mlock"):
        raise ValueError(
            f"Invalid v41_engram_table_mode={mode!r} (RELAX_DSV41_ENGRAM_TABLE_MODE), expected mmap, preload or mlock."
        )
    return mode


class _EngramTableModeProperty(EnvProperty):
    def parse(self, raw: str | None) -> str:
        # An explicit empty value must not silently opt a host into locking the tables.
        return validate_engram_table_mode(self._default if raw is None else raw)


class _PositiveFloatEnvProperty(EnvProperty):
    def parse(self, raw: str | None) -> float:
        seconds = super().parse(raw)
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"{self.env} must be a finite positive number")
        return seconds


class _QSAFusedAttentionProperty(EnvProperty):
    """Keep the boolean switch compatible while allowing explicit versioned
    backends."""

    def parse(self, raw: str | None) -> Any:
        value = raw.strip().lower() if raw is not None else ""
        if value in ("triton_v2", "triton_v3"):
            return value
        if value == "triton":
            return True
        return super().parse(raw)


class _EnvsMeta(type):
    """Rejects ``Envs.<NAME> = value``, which would destroy the binding.

    ``__set__`` only fires for *instance* attributes. Without this guard a
    class-level assignment replaces the :class:`EnvProperty` with a plain value,
    and that name stops tracking ``os.environ`` for the rest of the process —
    silently, and only for whichever code imported the class afterwards.
    """

    def __setattr__(cls, name: str, value: Any) -> None:
        if isinstance(cls.__dict__.get(name), EnvProperty):
            raise AttributeError(
                f"{cls.__name__}.{name} is a read-only environment binding. "
                f"Set os.environ[{name!r}] instead of assigning to it."
            )
        super().__setattr__(name, value)


class Envs(metaclass=_EnvsMeta):
    # ------------- GenRM -------------
    GENRM_SERVE_MAX_ONGOING_REQUESTS = EnvProperty("GENRM_SERVE_MAX_ONGOING_REQUESTS", int, 256, propagate=True)
    GENRM_HTTP_MAX_CONNECTIONS = EnvProperty("GENRM_HTTP_MAX_CONNECTIONS", int, 2048, propagate=True)
    GENRM_HTTP_MAX_KEEPALIVE_CONNECTIONS = EnvProperty(
        "GENRM_HTTP_MAX_KEEPALIVE_CONNECTIONS", int, 2048, propagate=True
    )
    GENRM_OFFLOAD_RELEASE_TIMEOUT_S = EnvProperty("GENRM_OFFLOAD_RELEASE_TIMEOUT_S", float, 120.0, propagate=True)
    GENRM_ENGINE_RETRY_ATTEMPTS = EnvProperty("GENRM_ENGINE_RETRY_ATTEMPTS", int, 3)
    GENRM_ENGINE_CACHE_REFRESH_COOLDOWN_S = EnvProperty("GENRM_ENGINE_CACHE_REFRESH_COOLDOWN_S", float, 5.0)

    # ------------- Rollout -------------
    ROLLOUT_SERVE_MAX_ONGOING_REQUESTS = EnvProperty("ROLLOUT_SERVE_MAX_ONGOING_REQUESTS", int, 256)
    ROLLOUT_IMAGE_FETCH_ATTEMPTS = EnvProperty("ROLLOUT_IMAGE_FETCH_ATTEMPTS", int, 3)
    ROLLOUT_IMAGE_FETCH_TIMEOUT_S = EnvProperty("ROLLOUT_IMAGE_FETCH_TIMEOUT_S", float, 10.0)
    ROLLOUT_IMAGE_FETCH_BACKOFF_S = EnvProperty("ROLLOUT_IMAGE_FETCH_BACKOFF_S", float, 0.5)
    RELAX_ELASTIC_NODE_GROUP = EnvProperty("RELAX_ELASTIC_NODE_GROUP", str, "elastic", propagate=True)

    # ------------- DCS -------------
    DCS_SERVE_MAX_ONGOING_REQUESTS = EnvProperty("DCS_SERVE_MAX_ONGOING_REQUESTS", int, 100)

    # ------------- Metrics -------------
    METRICS_SERVE_MAX_ONGOING_REQUESTS = EnvProperty("METRICS_SERVE_MAX_ONGOING_REQUESTS", int, 200)
    TENSORBOARD_DIR = EnvProperty("TENSORBOARD_DIR", str, None)
    TENSORBOARD_SYNC_INTERVAL_SECONDS = EnvProperty("TENSORBOARD_SYNC_INTERVAL_SECONDS", int, 10)
    CLEARML_PROJECT = EnvProperty("CLEARML_PROJECT", str, "unknown_project")
    CLEARML_TASK = EnvProperty("CLEARML_TASK", str, "unknown_task")
    CLEARML_TAGS = EnvProperty("CLEARML_TAGS", str, None)
    WANDB_API_KEY = EnvProperty("WANDB_API_KEY", str, None)
    WANDB_MODE = EnvProperty("WANDB_MODE", str, None)
    REGION = EnvProperty("REGION", str, None)
    USER = EnvProperty("USER", str, None)
    LOGNAME = EnvProperty("LOGNAME", str, None)

    # ------------- OPD / SGLang patches -------------
    RELAX_OPD_PER_POS_TOKEN_IDS = EnvProperty("RELAX_OPD_PER_POS_TOKEN_IDS", bool, False)
    RELAX_REPLAY_REFERENCES = EnvProperty("RELAX_REPLAY_REFERENCES", bool, False)
    RELAX_REPLAY_REGISTRATION = EnvProperty("RELAX_REPLAY_REGISTRATION", str, "")
    RELAX_REPLAY_RUN_ID = EnvProperty("RELAX_REPLAY_RUN_ID", str, "")
    RELAX_REPLAY_CAPACITY_MB = EnvProperty("RELAX_REPLAY_CAPACITY_MB", int, 16384)
    RELAX_OPTIMIZE_ROUTING_REPLAY = EnvProperty("RELAX_OPTIMIZE_ROUTING_REPLAY", bool, False)
    # Post-load TP straggler barrier in SGLang; zero keeps the upstream timeout.
    RELAX_MODEL_LOADING_TIMEOUT_S = EnvProperty("RELAX_MODEL_LOADING_TIMEOUT_S", int, 0)
    RELAX_FORCE_LOGPROBS_BASE64 = EnvProperty("RELAX_FORCE_LOGPROBS_BASE64", bool, False)

    # Megatron execution settings; recipes must explicitly opt in.
    RELAX_MEGATRON_SCOPED_ATEN_NO_FILL = EnvProperty("RELAX_MEGATRON_SCOPED_ATEN_NO_FILL", bool, False)
    RELAX_INLINE_OLD_LOG_PROBS = EnvProperty("RELAX_INLINE_OLD_LOG_PROBS", bool, False, propagate=True)
    # Megatron NPU GDN context-parallel all-to-all knobs (docker/npu_patch/megatron.patch).
    RELAX_GDN_A2A_ALIGN_BYTES = EnvProperty("RELAX_GDN_A2A_ALIGN_BYTES", int, 512, propagate=True)
    RELAX_GDN_LOCAL_GATE = EnvProperty("RELAX_GDN_LOCAL_GATE", bool, True, propagate=True)

    # Qwen model compatibility and optional training kernels.
    RELAX_LOGPROB_FAST_PATH = EnvProperty("RELAX_LOGPROB_FAST_PATH", bool, False)
    RELAX_FUSED_LOGPROB_ENTROPY = EnvProperty("RELAX_FUSED_LOGPROB_ENTROPY", bool, False)
    RELAX_SFT_RESIDENT_PARAM_OVERLAP = EnvProperty("RELAX_SFT_RESIDENT_PARAM_OVERLAP", bool, False)
    RELAX_AUTOTUNE_LOG_DIR = EnvProperty("RELAX_AUTOTUNE_LOG_DIR", str, None)
    RELAX_PROFILE_RANKS = EnvProperty("RELAX_PROFILE_RANKS", str, None)
    RELAX_PROFILE_GZIP_LEVEL = EnvProperty("RELAX_PROFILE_GZIP_LEVEL", int, None)
    QWEN38_MEGA_MOE = EnvProperty("QWEN38_MEGA_MOE", bool, False)
    RELAX_QWEN38_HC_FUSED_MIX = EnvProperty("RELAX_QWEN38_HC_FUSED_MIX", bool, True)
    RELAX_QWEN38_CHECKPOINT_CPU_OFFLOAD = EnvProperty("RELAX_QWEN38_CHECKPOINT_CPU_OFFLOAD", bool, False)
    RELAX_QWEN38_CHECKPOINT_ASYNC_D2H = EnvProperty("RELAX_QWEN38_CHECKPOINT_ASYNC_D2H", bool, False)
    RELAX_QWEN38_CHECKPOINT_H2D_PREFETCH = EnvProperty("RELAX_QWEN38_CHECKPOINT_H2D_PREFETCH", bool, False)
    RELAX_QWEN38_CHECKPOINT_CHUNK_BYTES = EnvProperty("RELAX_QWEN38_CHECKPOINT_CHUNK_BYTES", int, 1 << 30)
    RELAX_QWEN38_PLE_POINTWISE_CHUNK_ROWS = EnvProperty("RELAX_QWEN38_PLE_POINTWISE_CHUNK_ROWS", int, 0)
    RELAX_QWEN38_QSA_CACHE_CUTE_METADATA = EnvProperty("RELAX_QWEN38_QSA_CACHE_CUTE_METADATA", bool, True)
    RELAX_QWEN38_HC_RECOMPUTE_ACTIVATIONS = EnvProperty("RELAX_QWEN38_HC_RECOMPUTE_ACTIVATIONS", bool, False)
    RELAX_QWEN38_HC_HEAD_RECOMPUTE = EnvProperty("RELAX_QWEN38_HC_HEAD_RECOMPUTE", bool, False)
    RELAX_QWEN38_HC_TRITON_MIX = EnvProperty("RELAX_QWEN38_HC_TRITON_MIX", bool, False)
    RELAX_QWEN38_HC_FUSED_COMBINE = EnvProperty("RELAX_QWEN38_HC_FUSED_COMBINE", bool, True)
    RELAX_QWEN38_PLE_COMPACT_GRAD = EnvProperty("RELAX_QWEN38_PLE_COMPACT_GRAD", bool, False)
    RELAX_QWEN38_PLE_FUSED_CONV = EnvProperty("RELAX_QWEN38_PLE_FUSED_CONV", bool, False)
    RELAX_SELECTIVE_LOGITS = EnvProperty("RELAX_SELECTIVE_LOGITS", bool, False, propagate=True)
    RELAX_GRPO_CHUNKED_MTP_LOSS = EnvProperty("RELAX_GRPO_CHUNKED_MTP_LOSS", bool, False)
    RELAX_QWEN38_PLE_CP_FUSED_CONV = EnvProperty("RELAX_QWEN38_PLE_CP_FUSED_CONV", bool, False)
    RELAX_CP4_FLASH_QLA = EnvProperty("RELAX_CP4_FLASH_QLA", bool, False)
    RELAX_QWEN38_RECORD_FUNCTION_TAGS = EnvProperty("RELAX_QWEN38_RECORD_FUNCTION_TAGS", bool, False)
    RELAX_QWEN38_QSA_CP_TP_SELECTOR = EnvProperty("RELAX_QWEN38_QSA_CP_TP_SELECTOR", bool, False)
    RELAX_SFT_FUSED_LINEAR_CE = EnvProperty("RELAX_SFT_FUSED_LINEAR_CE", bool, False)
    # Independent opt-ins for K3 training operator benchmarks and deployment.
    RELAX_KIMI_K3_EXPERT_SPLIT = EnvProperty("RELAX_KIMI_K3_EXPERT_SPLIT", bool, False)
    RELAX_KIMI_K3_FUSED_SITU = EnvProperty("RELAX_KIMI_K3_FUSED_SITU", bool, False)
    RELAX_KIMI_K3_FUSED_ATTN_RES = EnvProperty("RELAX_KIMI_K3_FUSED_ATTN_RES", bool, False)
    RELAX_KIMI_K31_EXPANDED_DSA_BACKEND = EnvProperty("RELAX_KIMI_K31_EXPANDED_DSA_BACKEND", str, None)
    RELAX_KIMI_K31_DSA_SELECTION_REUSE = EnvProperty("RELAX_KIMI_K31_DSA_SELECTION_REUSE", bool, False)
    RELAX_KIMI_K31_DSA_FUSED_INDEXER = EnvProperty("RELAX_KIMI_K31_DSA_FUSED_INDEXER", bool, False)
    RELAX_KIMI_K31_DSA_QUERY_CHUNK_SIZE = EnvProperty("RELAX_KIMI_K31_DSA_QUERY_CHUNK_SIZE", int, 8192)
    RELAX_GLM53_DSA_SELECTION_REUSE = EnvProperty("RELAX_GLM53_DSA_SELECTION_REUSE", bool, False)
    RELAX_GLM53_DSA_SELECTOR_BACKEND = EnvProperty("RELAX_GLM53_DSA_SELECTOR_BACKEND", str, "native")
    RELAX_GLM53_TP_WEIGHT_GATHER = EnvProperty("RELAX_GLM53_TP_WEIGHT_GATHER", bool, False)
    RELAX_GLM53_KDA_OVERLAP = EnvProperty("RELAX_GLM53_KDA_OVERLAP", bool, False)
    RELAX_GLM53_RETAIN_ACTIVATIONS = EnvProperty("RELAX_GLM53_RETAIN_ACTIVATIONS", bool, False)
    RELAX_GLM53_MOE_REUSE = EnvProperty("RELAX_GLM53_MOE_REUSE", bool, False)
    RELAX_GLM53_P2P_SHAPES = EnvProperty("RELAX_GLM53_P2P_SHAPES", str, "")
    RELAX_GLM53_PIPELINE_ADAM = EnvProperty("RELAX_GLM53_PIPELINE_ADAM", bool, False)
    NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN = EnvProperty("NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN", str, "")
    RELAX_QWEN38_RETAIN_QSA_ATTENTION = EnvProperty("RELAX_QWEN38_RETAIN_QSA_ATTENTION", bool, False)
    RELAX_QWEN38_QSA_RETENTION_POLICY = EnvProperty("RELAX_QWEN38_QSA_RETENTION_POLICY", str, None)
    # Compatibility with the earlier 128K SFT recipe.
    AIO_TUNE_PP7_RETAIN = EnvProperty("AIO_TUNE_PP7_RETAIN", str, None)
    AIO_TUNE_PP7_FULL_LAYER = EnvProperty("AIO_TUNE_PP7_FULL_LAYER", str, None)
    AIO_TUNE_PP7_FULL_SCOPE = EnvProperty("AIO_TUNE_PP7_FULL_SCOPE", str, None)
    RELAX_QWEN38_ROUTER_SORTED_REPLAY = EnvProperty("RELAX_QWEN38_ROUTER_SORTED_REPLAY", bool, False)
    RELAX_QWEN38_GDN_STATE_REUSE = EnvProperty("RELAX_QWEN38_GDN_STATE_REUSE", bool, False)
    RELAX_QWEN38_GDN_OUTPUT_SAFE_CONFIG = EnvProperty("RELAX_QWEN38_GDN_OUTPUT_SAFE_CONFIG", bool, False)
    RELAX_QWEN38_QSA_FIXED_POOL = EnvProperty("RELAX_QWEN38_QSA_FIXED_POOL", bool, False)
    RELAX_QWEN38_FLA_CONV_CACHE_REUSE = EnvProperty("RELAX_QWEN38_FLA_CONV_CACHE_REUSE", bool, False)
    RELAX_QWEN38_PLE_STREAMED = EnvProperty("RELAX_QWEN38_PLE_STREAMED", bool, False)
    RELAX_QWEN38_PLE_SHARDED = EnvProperty("RELAX_QWEN38_PLE_SHARDED", bool, False)
    RELAX_QWEN38_QSA_FUSED_ATTENTION = _QSAFusedAttentionProperty("RELAX_QWEN38_QSA_FUSED_ATTENTION", bool, False)
    RELAX_QWEN38_QSA_COMMUNITY_BACKEND = EnvProperty("RELAX_QWEN38_QSA_COMMUNITY_BACKEND", str, "")
    RELAX_QWEN38_QSA_FLEX_SPARSE_MASK = EnvProperty("RELAX_QWEN38_QSA_FLEX_SPARSE_MASK", bool, True)
    RELAX_QWEN38_QSA_MIXED_FLEX_MAX_LEN = EnvProperty("RELAX_QWEN38_QSA_MIXED_FLEX_MAX_LEN", int, 16384)
    RELAX_QWEN38_QSA_MIXED_LONG_BACKEND = EnvProperty("RELAX_QWEN38_QSA_MIXED_LONG_BACKEND", str, "grouped")
    RELAX_QWEN38_QSA_MIXED_FLASH_MAX_LEN = EnvProperty("RELAX_QWEN38_QSA_MIXED_FLASH_MAX_LEN", int, -1)
    RELAX_QWEN38_QSA_NV_MAX_PACK_TOKENS = EnvProperty("RELAX_QWEN38_QSA_NV_MAX_PACK_TOKENS", int, 0)
    RELAX_QWEN38_QSA_GROUPED_BACKWARD_WARPS = EnvProperty("RELAX_QWEN38_QSA_GROUPED_BACKWARD_WARPS", int, 4)
    RELAX_QWEN38_QSA_GROUPED_BACKWARD_STAGES = EnvProperty("RELAX_QWEN38_QSA_GROUPED_BACKWARD_STAGES", int, 1)
    RELAX_QWEN38_QSA_GROUPED_BACKWARD_BLOCK_K = EnvProperty("RELAX_QWEN38_QSA_GROUPED_BACKWARD_BLOCK_K", int, 64)
    RELAX_QWEN38_QSA_GROUPED_CP_BF16 = EnvProperty("RELAX_QWEN38_QSA_GROUPED_CP_BF16", bool, True)
    RELAX_QWEN38_QSA_GROUPED_CSR_BACKWARD = EnvProperty("RELAX_QWEN38_QSA_GROUPED_CSR_BACKWARD", bool, False)
    RELAX_QWEN38_QSA_GROUPED_CSR_SPLIT_THRESHOLD = EnvProperty(
        "RELAX_QWEN38_QSA_GROUPED_CSR_SPLIT_THRESHOLD", int, 1024
    )
    RELAX_QWEN38_QSA_GROUPED_CSR_NUM_SPLITS = EnvProperty("RELAX_QWEN38_QSA_GROUPED_CSR_NUM_SPLITS", int, 8)
    RELAX_QWEN38_QSA_SELECTOR_COMPILE = EnvProperty("RELAX_QWEN38_QSA_SELECTOR_COMPILE", bool, False)
    RELAX_QSA_EXACT_FRESH_MODE = EnvProperty("RELAX_QSA_EXACT_FRESH_MODE", str, "")
    RELAX_QWEN38_QSA_SELECTOR_BACKEND = EnvProperty("RELAX_QWEN38_QSA_SELECTOR_BACKEND", str, "torch")
    RELAX_QWEN38_QSA_CP = EnvProperty("RELAX_QWEN38_QSA_CP", bool, False)
    RELAX_QWEN38_CP_QUAD_ZIGZAG = EnvProperty("RELAX_QWEN38_CP_QUAD_ZIGZAG", bool, False)
    RELAX_QWEN38_GDN_CP_PREBUILD_ROUTE = EnvProperty("RELAX_QWEN38_GDN_CP_PREBUILD_ROUTE", bool, False)
    RELAX_QWEN38_QSA_CPU_LAYOUT = EnvProperty("RELAX_QWEN38_QSA_CPU_LAYOUT", bool, False)
    RELAX_QWEN38_QSA_FUSED_SELECTOR = EnvProperty("RELAX_QWEN38_QSA_FUSED_SELECTOR", bool, False)
    RELAX_QWEN38_QSA_SELECTOR_TILE_MIB = EnvProperty("RELAX_QWEN38_QSA_SELECTOR_TILE_MIB", int, None)
    RELAX_QWEN38_QSA_LOCAL_QUERY = EnvProperty("RELAX_QWEN38_QSA_LOCAL_QUERY", bool, False)
    RELAX_QWEN38_QSA_RECOMPUTE_REPLAY = EnvProperty("RELAX_QWEN38_QSA_RECOMPUTE_REPLAY", bool, False)
    RELAX_QWEN38_QSA_ROUTED_QKV = EnvProperty("RELAX_QWEN38_QSA_ROUTED_QKV", bool, False)
    RELAX_QWEN38_QSA_TP_SELECTOR = EnvProperty("RELAX_QWEN38_QSA_TP_SELECTOR", bool, False)
    RELAX_QWEN38_QSA_SPARSE_BLOCKMASK = EnvProperty("RELAX_QWEN38_QSA_SPARSE_BLOCKMASK", bool, False)
    RELAX_HY4_CACHE_DISPATCH = EnvProperty("RELAX_HY4_CACHE_DISPATCH", bool, True, propagate=True)
    RELAX_SFT_SELECTIVE_MULTIMODAL_LOGITS = EnvProperty("RELAX_SFT_SELECTIVE_MULTIMODAL_LOGITS", bool, False)
    RELAX_SFT_ASSISTANT_MEDIA_TAGS_AS_TEXT = EnvProperty("RELAX_SFT_ASSISTANT_MEDIA_TAGS_AS_TEXT", bool, False)
    RELAX_LOGPROB_CE_IMPL = EnvProperty("RELAX_LOGPROB_CE_IMPL", str, "native")
    RELAX_MTP_CE_IMPL = EnvProperty("RELAX_MTP_CE_IMPL", str, "native")
    RELAX_SFT_MTP_ACCEPTANCE_METRICS = EnvProperty("RELAX_SFT_MTP_ACCEPTANCE_METRICS", bool, True)
    RELAX_SFT_PRE_SHIFTED_LABELS = EnvProperty("RELAX_SFT_PRE_SHIFTED_LABELS", bool, False)
    RELAX_MEGATRON_WEIGHT_DECAY_ALL_PARAMS = EnvProperty("RELAX_MEGATRON_WEIGHT_DECAY_ALL_PARAMS", bool, False)

    # ------------- Telemetry / Log -------------
    RELAX_TELEMETRY_HOOK = EnvProperty("RELAX_TELEMETRY_HOOK", str, None)
    RELAX_TRACING_ENABLED = EnvProperty("RELAX_TRACING_ENABLED", bool, False)
    RELAX_TRACING_ENDPOINT = EnvProperty("RELAX_TRACING_ENDPOINT", str, None)
    RELAX_TRACING_BACKENDS = EnvProperty("RELAX_TRACING_BACKENDS", str, "sglang,megatron")
    LOG_LEVEL = EnvProperty("LOG_LEVEL", str, "INFO")
    # Ray's own knob; it accepts "1" and "legacy", so it stays a string rather
    # than a bool to avoid rejecting a value Ray itself considers valid.
    RAY_DEBUG = EnvProperty("RAY_DEBUG", str, "0")

    # ------------- Device / Training -------------
    RELAX_DEVICE_TYPE = EnvProperty("RELAX_DEVICE_TYPE", str, "")
    RELAX_EMPTY_POLL_SLEEP_MS = EnvProperty("RELAX_EMPTY_POLL_SLEEP_MS", float, 50.0)
    RELAX_FETCH_SPLIT_MAX_RETRIES = EnvProperty("RELAX_FETCH_SPLIT_MAX_RETRIES", int, 20)
    RELAX_SFT_TQ_SHARDS = EnvProperty("RELAX_SFT_TQ_SHARDS", int, 1, propagate=True)
    WDM_MEDIA_BUNDLE_ROOTS = EnvProperty("WDM_MEDIA_BUNDLE_ROOTS", str, None, propagate=True)
    WDM_MEDIA_BUNDLE_SHARD_CACHE_SIZE = EnvProperty("WDM_MEDIA_BUNDLE_SHARD_CACHE_SIZE", int, 128, propagate=True)
    RELAX_GEMMA4_FORCE_FLEX_GLOBAL = EnvProperty("RELAX_GEMMA4_FORCE_FLEX_GLOBAL", bool, False)
    # Rebuild Qwen4 rotary frequencies in FP32; set to 0 only for legacy comparisons.
    RELAX_SFT_ROPE_FP32 = EnvProperty("RELAX_SFT_ROPE_FP32", bool, True, propagate=True)
    # Match Megatron's FP32 router projection/scores; 0 restores the legacy path.
    RELAX_SFT_ROUTER_FP32 = EnvProperty("RELAX_SFT_ROUTER_FP32", bool, True, propagate=True)
    RELAX_PARQUET_LAZY_READ = EnvProperty("RELAX_PARQUET_LAZY_READ", bool, False, propagate=True)
    RELAX_JSONL_INDEX_WORKERS = EnvProperty("RELAX_JSONL_INDEX_WORKERS", int, 16, propagate=True)
    RELAX_PROCESSOR_POOL_SIZE = EnvProperty("RELAX_PROCESSOR_POOL_SIZE", int, None, propagate=True)
    TOKENIZERS_PARALLELISM = EnvProperty("TOKENIZERS_PARALLELISM", str, "true", propagate=True)
    RELAX_LORA_A_INIT_METHOD = EnvProperty("RELAX_LORA_A_INIT_METHOD", str, "")
    RELAX_LORA_EXCLUDE_FROZEN_MODULES = EnvProperty("RELAX_LORA_EXCLUDE_FROZEN_MODULES", bool, False)
    RELAX_LORA_SHARE_EXPERT_ADAPTERS = EnvProperty("RELAX_LORA_SHARE_EXPERT_ADAPTERS", bool, None)

    # ------------- Straggler profiler (relax/utils/straggler) -------------
    RELAX_STRAGGLER_PROFILER = EnvProperty("RELAX_STRAGGLER_PROFILER", bool, False)
    RELAX_STRAGGLER_REPORT_INTERVAL = EnvProperty("RELAX_STRAGGLER_REPORT_INTERVAL", int, 10)
    RELAX_STRAGGLER_Z_THRESHOLD = EnvProperty("RELAX_STRAGGLER_Z_THRESHOLD", float, 3.0)
    RELAX_STRAGGLER_REL_THRESHOLD = EnvProperty("RELAX_STRAGGLER_REL_THRESHOLD", float, 0.10)
    RELAX_STRAGGLER_PERSIST_WINDOWS = EnvProperty("RELAX_STRAGGLER_PERSIST_WINDOWS", int, 3)
    RELAX_STRAGGLER_RECOVER_WINDOWS = EnvProperty("RELAX_STRAGGLER_RECOVER_WINDOWS", int, 2)
    RELAX_STRAGGLER_GATHER_TIMEOUT_S = EnvProperty("RELAX_STRAGGLER_GATHER_TIMEOUT_S", float, 60.0)
    # Sampled-step traces: written by the primary rank (default: straggler/ under --timeline-dump-dir,
    # off without either), newest TRACE_KEEP files kept.
    RELAX_STRAGGLER_TRACE_DIR = EnvProperty("RELAX_STRAGGLER_TRACE_DIR", str, "")
    RELAX_STRAGGLER_TRACE_KEEP = EnvProperty("RELAX_STRAGGLER_TRACE_KEEP", int, 50)
    # Level at start (0 paused, 1 coarse, 2 detail, 3 modules; -1: detail with a trace directory, else
    # coarse), and how often the primary rank polls the metrics service for a level change.
    RELAX_STRAGGLER_LEVEL = EnvProperty("RELAX_STRAGGLER_LEVEL", int, -1)
    RELAX_STRAGGLER_CONTROL_POLL_S = EnvProperty("RELAX_STRAGGLER_CONTROL_POLL_S", float, 5.0)

    # V4.1 Engram file mappings. Locking requires enough host RAM and memlock allowance.
    RELAX_DSV41_ENGRAM_TABLE_MODE = _EngramTableModeProperty(
        "RELAX_DSV41_ENGRAM_TABLE_MODE", str, "mmap", propagate=True
    )

    # ------------- DeepSeek-V4 MXFP4 QAT -------------
    # Used only by relax.models.deepseek_v4.provider.model_provider;
    # these settings do not enable QAT without selecting that custom model provider.
    # "native" (default): SFT V3, native P2 FP8 weights and configurable expert/indexer precision.
    # "stock_fp8": MXFP4 experts + stock TE FP8 GEMM/FP32 scales, no P2 overrides or indexer simulation.
    # stock_fp8 requires NVTE_FP8_BLOCK_SCALING_FP32_SCALES=1; overrides EXPERT_COMPUTE and INDEXER below.
    RELAX_DSV4_FP4_MODE = EnvProperty("RELAX_DSV4_FP4_MODE", str, "native")
    # native mode routed expert GEMM: "bf16" (default) or "fp8" (P2 weights). Both use MXFP4 effective weights.
    RELAX_DSV4_FP4_EXPERT_COMPUTE = EnvProperty("RELAX_DSV4_FP4_EXPERT_COMPUTE", str, "bf16")
    # native mode: enable MXFP4 QDQ on indexer Q/K after Hadamard (bool; default False).
    RELAX_DSV4_FP4_INDEXER = EnvProperty("RELAX_DSV4_FP4_INDEXER", bool, False)
    # Round final indexer scores to BF16 values, retaining FP32 storage (bool; default True).
    # Only applies when INDEXER is enabled; does not change the accumulation precision.
    RELAX_DSV4_FP4_BF16_SCORES = EnvProperty("RELAX_DSV4_FP4_BF16_SCORES", bool, True)
    # Directory for CPU-sampled FP32 master / recomputed MXFP4 update statistics (per-process/optimizer JSONL).
    # Unset or empty disables these statistics; this is not the model checkpoint directory.
    RELAX_DSV4_FP4_STATS_DIR = EnvProperty("RELAX_DSV4_FP4_STATS_DIR", str, None)
    # Positive integer (default 10): record every N successful local optimizer updates, not global steps.
    # Initialization/resume also records a fresh comparison baseline; requires STATS_DIR.
    RELAX_DSV4_FP4_STATS_INTERVAL = EnvProperty("RELAX_DSV4_FP4_STATS_INTERVAL", int, 10)

    # ------------- FSDPTurbo backend checkpointing -------------
    # DCP sharded checkpoints are the default; set to "0" for legacy rank-0 full-gather HF checkpoints.
    RELAX_FSDPTURBO_CKPT_DCP = EnvProperty("RELAX_FSDPTURBO_CKPT_DCP", bool, True)
    # Optional HF export for external consumers; rank-0 gather is expensive and resume never reads it.
    RELAX_FSDPTURBO_CKPT_EXPORT_HF = EnvProperty("RELAX_FSDPTURBO_CKPT_EXPORT_HF", bool, False)

    # ------------- FSDPTurbo colocated RL offload -------------
    # Reuse pinned host backup buffers across offload/restore cycles; set to "0"
    # on hosts without spare RAM for the unswappable pinned budget.
    RELAX_FSDPTURBO_HOST_POOL = EnvProperty("RELAX_FSDPTURBO_HOST_POOL", bool, True, propagate=True)

    # ------------- Compiled kernel cache -------------
    # Carry the launcher session through detached Serve replicas to TrainGroup.
    # actor_group.py sets compiler-specific paths only on training actors.
    RELAX_KERNEL_CACHE_DIR = EnvProperty("RELAX_KERNEL_CACHE_DIR", str, None, propagate=True)
    RELAX_KERNEL_CACHE_LOCAL_DIR = EnvProperty("RELAX_KERNEL_CACHE_LOCAL_DIR", str, None, propagate=True)
    RELAX_KERNEL_CACHE_SESSION_ID = EnvProperty("RELAX_KERNEL_CACHE_SESSION_ID", str, None, propagate=True)
    RELAX_KERNEL_CACHE_KEY = EnvProperty("RELAX_KERNEL_CACHE_KEY", str, None, propagate=True)
    RELAX_KERNEL_CACHE_BUILD_FINGERPRINT = EnvProperty(
        "RELAX_KERNEL_CACHE_BUILD_FINGERPRINT", str, None, propagate=True
    )
    RELAX_KERNEL_CACHE_BUILD_KEY = EnvProperty("RELAX_KERNEL_CACHE_BUILD_KEY", str, None, propagate=True)
    RELAX_KERNEL_CACHE_COMPRESSION = EnvProperty("RELAX_KERNEL_CACHE_COMPRESSION", str, "none", propagate=True)
    RELAX_KERNEL_CACHE_SYNC_INTERVAL_SEC = EnvProperty(
        "RELAX_KERNEL_CACHE_SYNC_INTERVAL_SEC", int, 900, propagate=True
    )
    RELAX_KERNEL_CACHE_LEASE_TIMEOUT_SEC = EnvProperty(
        "RELAX_KERNEL_CACHE_LEASE_TIMEOUT_SEC", int, 600, propagate=True
    )
    RELAX_KERNEL_CACHE_STARTUP_TIMEOUT_SEC = EnvProperty(
        "RELAX_KERNEL_CACHE_STARTUP_TIMEOUT_SEC", int, 7200, propagate=True
    )
    RELAX_KERNEL_CACHE_HEARTBEAT_INTERVAL_SEC = EnvProperty(
        "RELAX_KERNEL_CACHE_HEARTBEAT_INTERVAL_SEC", int, 30, propagate=True
    )
    RELAX_KERNEL_CACHE_EXIT_TIMEOUT_SEC = EnvProperty("RELAX_KERNEL_CACHE_EXIT_TIMEOUT_SEC", int, 600, propagate=True)

    # ------------- S3 model cache cleanup -------------
    RELAX_S3_MODEL_CLEANUP_TASK_TIMEOUT_S = EnvProperty("RELAX_S3_MODEL_CLEANUP_TASK_TIMEOUT_S", float, 600.0)
    RELAX_S3_MODEL_CLEANUP_CANCEL_TIMEOUT_S = EnvProperty("RELAX_S3_MODEL_CLEANUP_CANCEL_TIMEOUT_S", float, 30.0)

    # ------------- Extra Modules -------------
    RELAX_EXTRA_MODULES = EnvProperty("RELAX_EXTRA_MODULES", str, "", propagate=True)
    RELAX_PROPAGATE_ENV_VARS = EnvProperty("RELAX_PROPAGATE_ENV_VARS", str, "")
    # Training scripts can replace the generic passthrough list. Always carry the selected failure policy.
    RELAX_SKIP_NONFINITE_GRAD = EnvProperty("RELAX_SKIP_NONFINITE_GRAD", bool, False, propagate=True)
    # Rollout-only NAME=VALUE pairs; NPU/CANN performance knobs can hang FSDP backward in training actors.
    RELAX_ROLLOUT_EXTRA_ENV_VARS = EnvProperty("RELAX_ROLLOUT_EXTRA_ENV_VARS", str, "")
    # GenRM-only NAME=VALUE pairs; engine-only memory/CANN knobs (e.g. SGLANG_NPU_SLEEP_COMM=1) must
    # stay scoped to the GenRM engines and never reach rollout engines or training actors. GenRMManager
    # runs inside the detached GenRM Serve replica, so the value must propagate from the driver to
    # survive reused Ray clusters (a setdefault passthrough only; the pairs still expand inside
    # GenRMManager and stay scoped to the GenRM engines).
    RELAX_GENRM_EXTRA_ENV_VARS = EnvProperty("RELAX_GENRM_EXTRA_ENV_VARS", str, "", propagate=True)

    # Model numerical alignment; enabled only by an explicit recipe.
    RELAX_QWEN38_GDN_BF16_EXP = EnvProperty("RELAX_QWEN38_GDN_BF16_EXP", bool, False)
    RELAX_QWEN38_FP32_ROUTER = EnvProperty("RELAX_QWEN38_FP32_ROUTER", bool, False)
    RELAX_SG_ATTN_TP_FP32_REDUCE = EnvProperty("RELAX_SG_ATTN_TP_FP32_REDUCE", bool, False)
    RELAX_GDN_PREFILL_FP32_PRODUCT = EnvProperty("RELAX_GDN_PREFILL_FP32_PRODUCT", bool, False)
    RELAX_GDN_DECODE_FP32_PRODUCT = EnvProperty("RELAX_GDN_DECODE_FP32_PRODUCT", bool, False)
    RELAX_GDN_NORM_BF16_ROUND = EnvProperty("RELAX_GDN_NORM_BF16_ROUND", bool, False)
    RELAX_HC_MCORE_PRECISION = EnvProperty("RELAX_HC_MCORE_PRECISION", bool, False)
    RELAX_HC_MCORE_PRECISION_SCOPE = EnvProperty("RELAX_HC_MCORE_PRECISION_SCOPE", str, "both")
    RELAX_GDN_MATCH_TRAINING_CONV = EnvProperty("RELAX_GDN_MATCH_TRAINING_CONV", bool, False)
    RELAX_HC_MATCH_TRAINING = EnvProperty("RELAX_HC_MATCH_TRAINING", bool, False)
    RELAX_GDN_MATCH_TRAINING_SOLVE = EnvProperty("RELAX_GDN_MATCH_TRAINING_SOLVE", bool, False)
    RELAX_GDN_MATCH_TRAINING_QK_NORM = EnvProperty("RELAX_GDN_MATCH_TRAINING_QK_NORM", bool, False)
    RELAX_GDN_STABLE_SOFTPLUS = EnvProperty("RELAX_GDN_STABLE_SOFTPLUS", bool, False)
    RELAX_GDN_PREFILL_BETA_BF16 = EnvProperty("RELAX_GDN_PREFILL_BETA_BF16", bool, False)
    RELAX_GDN_PREFILL_FULLCORE = EnvProperty("RELAX_GDN_PREFILL_FULLCORE", bool, False)
    RELAX_QWEN38_HC_FIXED_DOWN = EnvProperty("RELAX_QWEN38_HC_FIXED_DOWN", bool, False)
    RELAX_QWEN38_PLE_MCORE_GATE = EnvProperty("RELAX_QWEN38_PLE_MCORE_GATE", bool, False)
    RELAX_QSA_FIXED_KERNEL_CONFIG = EnvProperty("RELAX_QSA_FIXED_KERNEL_CONFIG", bool, False)
    RELAX_QSA_MATCH_TRAINING_SCALE = EnvProperty("RELAX_QSA_MATCH_TRAINING_SCALE", bool, False)
    RELAX_QSA_MATCH_TRAINING_OUTPUT_GATE = EnvProperty("RELAX_QSA_MATCH_TRAINING_OUTPUT_GATE", bool, False)
    RELAX_MOE_MCORE_WEIGHTED_ACTIVATION = EnvProperty("RELAX_MOE_MCORE_WEIGHTED_ACTIVATION", bool, False)
    RELAX_MOE_MATCH_TRAINING_ROUTED_EXPERT = EnvProperty("RELAX_MOE_MATCH_TRAINING_ROUTED_EXPERT", bool, False)
    RELAX_MOE_MATCH_TRAINING_SHARED_EXPERT = EnvProperty("RELAX_MOE_MATCH_TRAINING_SHARED_EXPERT", bool, False)

    # ------------- SGLang engine memory snapshot -------------
    # Internal, set by SGLangEngine._init_normal when --record-memory-history is on; the
    # spawned SGLang server/scheduler subprocesses inherit them. Recording is process-local:
    # each scheduler subprocess (model + KV cache live there) starts the allocator history
    # by itself. Not a user knob — follow --record-memory-history instead.
    RELAX_SGLANG_RECORD_MEMORY_HISTORY = EnvProperty("RELAX_SGLANG_RECORD_MEMORY_HISTORY", bool, False)
    RELAX_SGLANG_MEMORY_SNAPSHOT_DIR = EnvProperty("RELAX_SGLANG_MEMORY_SNAPSHOT_DIR", str, None)
    # Unique per engine server (class + engine rank + host + port); names the dump-request
    # trigger file so co-located teachers/GenRM engines never cross-trigger.
    RELAX_SGLANG_MEMORY_SNAPSHOT_TAG = EnvProperty("RELAX_SGLANG_MEMORY_SNAPSHOT_TAG", str, None)
    # The engine's first physical card on the node; schedulers are ranked base + tp_rank,
    # which RELAX_PROFILE_RANKS filters by (physical card ids, like the training side's
    # global ranks on a full-node fsdp_turbo run).
    RELAX_SGLANG_BASE_GPU_ID = EnvProperty("RELAX_SGLANG_BASE_GPU_ID", int, None)

    # ------------- Env validation -------------
    RELAX_STRICT_ENV = EnvProperty("RELAX_STRICT_ENV", bool, False)
    RELAX_EXTRA_ENV_ALLOWLIST = EnvProperty("RELAX_EXTRA_ENV_ALLOWLIST", str, "")

    # ------------- Healthcheck -------------
    # Unset means "keep whatever the caller passed in", hence a None default.
    RELAX_ROLLOUT_HEALTHCHECK_TIMEOUT = EnvProperty("RELAX_ROLLOUT_HEALTHCHECK_TIMEOUT", int, None)

    # ------------- Inference recovery -------------
    RELAX_INFERENCE_RECOVERY_MAX_ATTEMPTS = EnvProperty("RELAX_INFERENCE_RECOVERY_MAX_ATTEMPTS", int, 3)
    RELAX_INFERENCE_RECOVERY_DRAIN_TIMEOUT = EnvProperty("RELAX_INFERENCE_RECOVERY_DRAIN_TIMEOUT", float, 180.0)

    # ------------- Scale-out / weight-sync -------------
    # Per-replica failure reasons are canonicalized and bounded before they reach
    # ScaleOutRequest.error_message (exposed via /status and the monitor TUI).
    RELAX_SCALE_OUT_MAX_REASON_ITEMS = EnvProperty("RELAX_SCALE_OUT_MAX_REASON_ITEMS", int, 3)
    RELAX_SCALE_OUT_MAX_REASON_ITEM_LEN = EnvProperty("RELAX_SCALE_OUT_MAX_REASON_ITEM_LEN", int, 120)
    RELAX_SCALE_OUT_MAX_REASON_TOTAL_LEN = EnvProperty("RELAX_SCALE_OUT_MAX_REASON_TOTAL_LEN", int, 512)
    # Weight-send NCCL group rank-0 bind window. Kept below the Linux ephemeral
    # range (32768-60999) to avoid collision with OS-assigned ephemeral ports;
    # allocation never returns a port >= *_PORT_MAX.
    RELAX_WEIGHT_SYNC_PORT_BASE = EnvProperty("RELAX_WEIGHT_SYNC_PORT_BASE", int, 20000)
    RELAX_WEIGHT_SYNC_PORT_MAX = EnvProperty("RELAX_WEIGHT_SYNC_PORT_MAX", int, 32000)
    # Full group-init attempts for self-healing on bind/init failure.
    RELAX_WEIGHT_SYNC_MAX_INIT_ATTEMPTS = EnvProperty("RELAX_WEIGHT_SYNC_MAX_INIT_ATTEMPTS", int, 4)
    # NCCL group initialization and broadcasts for independent colocate engines.
    RELAX_COLOCATE_NCCL_TIMEOUT_SECS = _PositiveFloatEnvProperty("RELAX_COLOCATE_NCCL_TIMEOUT_SECS", float, 30.0)
    RELAX_COLOCATE_EVICTION_GRACE_SECS = _PositiveFloatEnvProperty("RELAX_COLOCATE_EVICTION_GRACE_SECS", float, 30.0)
    # Independent rendezvous window for the precheck subprocesses; must not
    # overlap the real direct-sync window above.
    RELAX_SCALE_WEIGHT_SYNC_PRECHECK_PORT_BASE = EnvProperty("RELAX_SCALE_WEIGHT_SYNC_PRECHECK_PORT_BASE", int, 18000)
    RELAX_SCALE_WEIGHT_SYNC_PRECHECK_PORT_MAX = EnvProperty("RELAX_SCALE_WEIGHT_SYNC_PRECHECK_PORT_MAX", int, 20000)
    RELAX_SCALE_WEIGHT_SYNC_PRECHECK_MAX_ATTEMPTS = EnvProperty(
        "RELAX_SCALE_WEIGHT_SYNC_PRECHECK_MAX_ATTEMPTS", int, 2
    )
    # Minimum free VRAM before launching a probe (CUDA context + small NCCL bufs).
    RELAX_SCALE_WEIGHT_SYNC_PRECHECK_MIN_FREE_BYTES = EnvProperty(
        "RELAX_SCALE_WEIGHT_SYNC_PRECHECK_MIN_FREE_BYTES", int, 512 * 1024**2
    )

    # ------------- Routing Replay -------------
    ENABLE_ROUTING_REPLAY = EnvProperty("ENABLE_ROUTING_REPLAY", bool, False)

    # ------------- TGD Profiling -------------
    RELAX_TGD_PROFILE = EnvProperty("RELAX_TGD_PROFILE", bool, False)
    RELAX_TGD_PROFILE_EVERY = EnvProperty("RELAX_TGD_PROFILE_EVERY", int, 50)

    # ------------- Trajectory replay capture -------------
    # Opt-in production capture. MegatronTrainRayActor.init calls
    # maybe_enable_from_env — no CLI argument-parsing change.
    RELAX_REPLAY_CAPTURE = EnvProperty("RELAX_REPLAY_CAPTURE", bool, False)
    RELAX_REPLAY_CAPTURE_DIR = EnvProperty("RELAX_REPLAY_CAPTURE_DIR", str, None)
    # Comma-separated actor steps as ROLLOUT_ID:STEP_ID (e.g. "0:0,0:1"). Unset = all.
    RELAX_REPLAY_CAPTURE_STEPS = EnvProperty("RELAX_REPLAY_CAPTURE_STEPS", str, None)
    # Comma-separated rollout ids (e.g. "0,1"). Unset = all.
    RELAX_REPLAY_CAPTURE_ROLLOUTS = EnvProperty("RELAX_REPLAY_CAPTURE_ROLLOUTS", str, None)

    # ------------- SGLang Speculative Decoding & External Packages -----------
    SGLANG_ENABLE_SPEC_V2 = EnvProperty("SGLANG_ENABLE_SPEC_V2", str, "")
    SGLANG_EXTERNAL_MODEL_PACKAGE = EnvProperty("SGLANG_EXTERNAL_MODEL_PACKAGE", str, None)
    SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE = EnvProperty("SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE", str, None)
    SGLANG_EXTERNAL_MM_MODEL_ARCH = EnvProperty("SGLANG_EXTERNAL_MM_MODEL_ARCH", str, None)

    # ------------- Distributed Runtime -------------
    LOCAL_RANK = EnvProperty("LOCAL_RANK", int, 0)
    RANK = EnvProperty("RANK", int, 0)
    SLURM_JOB_NUM_NODES = EnvProperty("SLURM_JOB_NUM_NODES", int, 1)
    SLURM_JOB_ID = EnvProperty("SLURM_JOB_ID", str, None)
    # Required for multinode launches; `command_utils` raises when either is unset.
    SLURM_JOB_HOSTNAMES = EnvProperty("SLURM_JOB_HOSTNAMES", str, None)
    SLURM_NODEID = EnvProperty("SLURM_NODEID", int, None)
    MASTER_ADDR = EnvProperty("MASTER_ADDR", str, "127.0.0.1")
    RAY_JOB_ID = EnvProperty("RAY_JOB_ID", str, None)
    RELAX_LAUNCHER_NAMESPACE = EnvProperty("RELAX_LAUNCHER_NAMESPACE", str, None)
    RELAX_AGENTIC_LAUNCHER_CONCURRENCY = EnvProperty("RELAX_AGENTIC_LAUNCHER_CONCURRENCY", str, None)
    SLIME_HOST_IP = EnvProperty("SLIME_HOST_IP", str, None)
    SLIME_PREFER_IPV6 = EnvProperty("SLIME_PREFER_IPV6", bool, False)

    # ------------- Launcher scripts -------------
    SLIME_SCRIPT_EXTERNAL_RAY = EnvProperty("SLIME_SCRIPT_EXTERNAL_RAY", bool, False)
    SLIME_SCRIPT_ENABLE_RAY_SUBMIT = EnvProperty("SLIME_SCRIPT_ENABLE_RAY_SUBMIT", bool, True)
    SLIME_TEST_ENABLE_INFINITE_RUN = EnvProperty("SLIME_TEST_ENABLE_INFINITE_RUN", bool, False)
    GITHUB_COMMIT_NAME = EnvProperty("GITHUB_COMMIT_NAME", str, None)

    # ------------- Agentic runner -------------
    RELAX = EnvProperty("RELAX", str, None)

    # ------------- Entrypoint / launcher scripts -------------
    # Set by scripts/entrypoint/*.sh; read back by the training scripts to
    # detect whether they were invoked through an entrypoint wrapper.
    RELAX_ENTRYPOINT_MODE = EnvProperty("RELAX_ENTRYPOINT_MODE", str, None)
    # Forwarded to the SGLang/torch-memory-saver side, not parsed by Relax, so
    # it stays a raw string.
    RELAX_SKIP_TORCH_MEMORY_SAVER = EnvProperty("RELAX_SKIP_TORCH_MEMORY_SAVER", str, "0")
    SLIME_LAYER_SNAPSHOT = EnvProperty("SLIME_LAYER_SNAPSHOT", str, "0")
    SLIME_ENABLE_PROFILING = EnvProperty("SLIME_ENABLE_PROFILING", str, "false")

    # ------------- Agentic session subprocesses -------------
    # Written into the runner subprocess environment by agentic/pipeline/runtime.py.
    RELAX_BASE_URL = EnvProperty("RELAX_BASE_URL", str, None)
    RELAX_SESSION_ID = EnvProperty("RELAX_SESSION_ID", str, None)
    RELAX_GROUP_ID = EnvProperty("RELAX_GROUP_ID", str, None)
    RELAX_ROLLOUT_MODE = EnvProperty("RELAX_ROLLOUT_MODE", str, None)
    RELAX_SESSION_IO_DIR = EnvProperty("RELAX_SESSION_IO_DIR", str, None)
    RELAX_INPUT_JSON = EnvProperty("RELAX_INPUT_JSON", str, None)
    RELAX_OUTPUT_JSON = EnvProperty("RELAX_OUTPUT_JSON", str, None)

    # ------------- Debug tooling (scripts/tools/repro_*) -------------
    # Declared, though only scripts/tools reads them, so that exporting one in
    # a shell does not make a subsequent training run fail validation.
    RELAX_REPRO_ROLE = EnvProperty("RELAX_REPRO_ROLE", str, None)
    RELAX_REPRO_ONLY_LOAD_WEIGHT = EnvProperty("RELAX_REPRO_ONLY_LOAD_WEIGHT", str, "1")
    RELAX_REPRO_PROFILE = EnvProperty("RELAX_REPRO_PROFILE", str, "0")
    RELAX_REPRO_PROFILE_DIR = EnvProperty("RELAX_REPRO_PROFILE_DIR", str, None)
    RELAX_REPRO_PROFILE_EXIT_AFTER_DUMP = EnvProperty("RELAX_REPRO_PROFILE_EXIT_AFTER_DUMP", str, "0")
    RELAX_REPRO_PROFILE_STEPS = EnvProperty("RELAX_REPRO_PROFILE_STEPS", int, 50)
    RELAX_REPRO_PROFILE_WARMUP = EnvProperty("RELAX_REPRO_PROFILE_WARMUP", int, 5)
    RELAX_DEBUG_DSV4_CP_P2P_WARMUP = EnvProperty("RELAX_DEBUG_DSV4_CP_P2P_WARMUP", bool, False)
    RELAX_DEBUG_DSV4_PP_GROUP_WARMUP = EnvProperty("RELAX_DEBUG_DSV4_PP_GROUP_WARMUP", bool, False)

    # ------------- NCCL / FP8 -------------
    NCCL_CUMEM_ENABLE = EnvProperty("NCCL_CUMEM_ENABLE", str, "0")
    NVTE_FP8_BLOCK_SCALING_FP32_SCALES = EnvProperty("NVTE_FP8_BLOCK_SCALING_FP32_SCALES", str, "1")
    RELAX_FP8_BF16_SENDER_PRESERVE_UE8M0_GRID = EnvProperty("RELAX_FP8_BF16_SENDER_PRESERVE_UE8M0_GRID", str, "0")


def iter_env_properties() -> Iterator[tuple[str, EnvProperty]]:
    """Yield every ``(attribute_name, binding)`` declared on
    :class:`Envs`."""
    for name, value in vars(Envs).items():
        if isinstance(value, EnvProperty):
            yield name, value


def propagated_env_vars() -> dict[str, str]:
    """Collect raw driver values opted into Ray worker propagation."""
    return {
        prop.env: value
        for _, prop in iter_env_properties()
        if prop.propagate and (value := os.environ.get(prop.env)) is not None
    }


def known_env_names() -> frozenset[str]:
    """Every environment variable name declared on :class:`Envs`."""
    return frozenset(prop.env for _, prop in iter_env_properties())


def resolve_in(name: str, environment: Mapping[str, str]) -> Any:
    """Resolve the binding *name* against *environment* rather than
    ``os.environ``.

    Needed by :func:`validate_env`, which inspects the driver environment
    merged with variables that only exist in ``configs/env.yaml``: reading
    ``Envs.<NAME>`` there would silently miss anything supplied that way.
    """
    binding = vars(Envs).get(name)
    if not isinstance(binding, EnvProperty):
        raise KeyError(f"{name} is not a declared environment binding")
    return binding.parse(environment.get(binding.env))


def format_effective_config() -> str:
    """Render the resolved value of every declared variable, for
    diagnostics."""
    lines: list[str] = []
    for name, prop in sorted(iter_env_properties()):
        origin = "env" if is_env_set(prop.env) else "default"
        try:
            value: Any = mask_if_sensitive(prop.env, prop.resolve())
        except ValueError as exc:
            value = f"<invalid: {exc}>"
        lines.append(f"  {name} = {value!r} ({origin})")
    return "Relax effective configuration:\n" + "\n".join(lines)


def validate_env(extra_env: Mapping[str, str] | None = None) -> None:
    """Check the environment at startup. Removed selective logits options
    require migration. For other variables:

    1. A *declared* variable whose value cannot be parsed raises. Resolution is
       lazy, so a bad value would otherwise surface at an arbitrary later point
       — inside a hot loop or a worker import — rather than at startup. This one is
       fatal because the run will genuinely misbehave: ``RELAX_TGD_PROFILE=ture``
       is not profiling anything.
    2. A variable under :data:`OWNED_ENV_PREFIXES` that no :class:`EnvProperty`
       declares is only *warned* about. It usually means a knob was added to
       ``RUNTIME_ENV_JSON`` that no code reads (or an existing name was
       mistyped), which is a code-hygiene problem rather than a reason to
       refuse to start — plenty of scripts carry historical exports. Set
       ``RELAX_STRICT_ENV=1`` to promote it to an error in CI, or list known-good
       names in ``RELAX_EXTRA_ENV_ALLOWLIST`` (comma-separated) to keep the
       warning meaningful — plugins loaded via ``RELAX_EXTRA_MODULES`` own their
       own ``RELAX_*`` knobs and legitimately land here.

    ``extra_env`` carries variables destined for Ray workers but absent from the
    driver's own environment (``configs/env.yaml``), so they are checked before
    any worker is created.
    """
    from relax.utils.logging_utils import get_logger

    logger = get_logger(__name__)

    environment: dict[str, str] = dict(os.environ)
    if extra_env:
        environment.update({str(key): str(value) for key, value in extra_env.items()})

    for name in ("RELAX_SFT_SELECTIVE_LOGITS", "RELAX_RL_SELECTIVE_LOGITS"):
        if name in environment:
            raise ValueError(f"{name} has been removed. Use RELAX_SELECTIVE_LOGITS instead.")

    # Parse declared variables first, so that reading the settings below cannot
    # itself raise an unreported error.
    invalid: list[str] = []
    for _, prop in sorted(iter_env_properties()):
        try:
            prop.parse(environment.get(prop.env))
        except ValueError as exc:
            invalid.append(str(exc))
    if invalid:
        raise ValueError("Invalid environment variable values:\n  - " + "\n  - ".join(invalid))

    # Both settings are read out of `environment`, not `Envs`: they may have
    # been supplied through `configs/env.yaml` and so exist only in `extra_env`,
    # never in the driver's own os.environ.
    allowlist_raw = resolve_in("RELAX_EXTRA_ENV_ALLOWLIST", environment)
    allowlist = {name.strip() for name in allowlist_raw.split(",") if name.strip()}
    known = known_env_names()
    unknown = sorted(
        name
        for name in environment
        if name.startswith(OWNED_ENV_PREFIXES)
        and not name.startswith(IGNORED_ENV_PREFIXES)
        and name not in known
        and name not in allowlist
    )
    if not unknown:
        return

    message = (
        f"Unregistered environment variables in a Relax-owned namespace: {unknown}. "
        f"Nothing reads them, so they have no effect. Declare each one as an EnvProperty in "
        f"relax/utils/env.py::Envs so its type and default live alongside the rest of "
        f"the configuration, and read it via Envs.<NAME> rather than os.environ. "
        f"Silence known-good names with RELAX_EXTRA_ENV_ALLOWLIST."
    )
    if resolve_in("RELAX_STRICT_ENV", environment):
        raise ValueError(message)
    logger.warning(message)
