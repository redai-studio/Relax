# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Configuration shared by data preparation, Ray placement and SpecForge recipe
generation.

Read by examples.specforge.train from a workflow mapping or a
specforge_workflow YAML block.
"""

import copy
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator

from .training.draft_config import dflash_target_keys


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# Sentinel used by the shipped multi-node example config. Rejected outright so
# a copied-but-unedited config fails at validation instead of at rendezvous.
_MASTER_ADDR_PLACEHOLDER = "REPLACE_WITH_NODE0_IP"
_UNEXPANDED_PLACEHOLDER = re.compile(r"\$\{[^}]*\}|\$[A-Za-z_][A-Za-z0-9_]*")


class GenerationServerError(RuntimeError):
    """Infrastructure failure: leave unfinished events available for resume."""


@dataclass(frozen=True)
class ServerConfig:
    tp_size: int
    nnodes: int = 1
    ray_address: Literal["attached"] = "attached"
    node_group: str | None = None
    startup_timeout: float = 1800
    shutdown_timeout: float = 30
    mem_fraction_static: float = 0.85
    chunked_prefill_size: int = 4096
    moe_runner_backend: str | None = None
    num_replicas: int = 1

    def __post_init__(self) -> None:
        if self.tp_size < 1 or self.nnodes < 1 or self.tp_size % self.nnodes:
            raise ValueError("tp_size must be positive and divisible by nnodes")
        if not 1 <= self.num_replicas <= 3333:
            raise ValueError("num_replicas must be between 1 and 3333 (bounded engine port range)")
        if not all(math.isfinite(v) and v > 0 for v in (self.startup_timeout, self.shutdown_timeout)):
            raise ValueError("Startup and shutdown timeouts must be finite and positive")
        if not 0 < self.mem_fraction_static < 1 or self.chunked_prefill_size < 1:
            raise ValueError("Invalid memory fraction or chunked prefill size")


class AgentSparkConfig(StrictModel):
    base_url: str = Field(min_length=1)
    callback_host: str = Field(min_length=1)
    model: str = Field(default="Kimi-K3", min_length=1)
    agent: str = Field(default="diandian", min_length=1)
    max_turns: int = Field(default=16, gt=0)
    session_timeout: float = Field(default=1200, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _validate_network(self):
        from ipaddress import IPv4Address
        from urllib.parse import urlsplit

        url = urlsplit(self.base_url)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username is not None
            or url.query
            or url.fragment
        ):
            raise ValueError("AgentSpark requires an HTTP(S) service URL without credentials or query")
        host = IPv4Address(self.callback_host)
        if host.is_unspecified or host.is_multicast:
            raise ValueError("Set callback_host to the reachable IPv4 address of the Regen driver")
        return self


class RegenStage(StrictModel):
    agentspark: AgentSparkConfig | None = None
    server: ServerConfig
    sampling: dict[str, Any] = Field(default_factory=dict)
    concurrency: int = Field(default=4, gt=0)
    request_timeout: float = Field(default=600, gt=0)
    max_attempts: int = Field(default=3, gt=0)
    retry_errors: bool = False
    encoding_path: str | None = None


class DataPreparation(StrictModel):
    """Canonical rows with regen, or already rendered rows when regen is
    omitted."""

    source: str = Field(min_length=1)
    target_revision: str | list[str | int | None] = Field(min_length=1)
    regen: RegenStage | None = None
    resume: bool = False
    enable_thinking: bool | None = None


class RunConfig(StrictModel):
    id: str
    output_dir: str
    stages: List[Literal["init", "train", "export"]] = Field(default=["init", "train", "export"], min_length=1)


class TopologyConfig(StrictModel):
    """Trainer topology resolved from the Ray placement before launching
    torchrun."""

    nnodes: int = 1
    nproc_per_node: int
    node_rank: int = 0
    master_addr: str = "127.0.0.1"
    master_port: int = 29500

    @model_validator(mode="after")
    def _validate_topology(self, info: ValidationInfo):
        if self.nnodes < 1:
            raise ValueError(f"topology.nnodes must be >= 1, got {self.nnodes}")
        if self.nproc_per_node < 1:
            raise ValueError(f"topology.nproc_per_node must be >= 1, got {self.nproc_per_node}")
        if not 0 <= self.node_rank < self.nnodes:
            raise ValueError(
                f"topology.node_rank must be in [0, nnodes), got node_rank={self.node_rank} with nnodes={self.nnodes}"
            )
        # torchrun's rendezvous needs an address the *other* nodes can dial.
        # A loopback (or never-substituted placeholder) master_addr silently
        # produces nnodes independent single-node process groups that each hang
        # waiting for peers, which is far harder to diagnose than a config error.
        # Ray resolves the address after placement. Manual launches still must
        # provide a routable address; the resolved Ray config is revalidated.
        ray_managed = (info.context or {}).get("ray_managed", False)
        if self.nnodes > 1 and not ray_managed:
            unusable = {"127.0.0.1", "localhost", "::1", _MASTER_ADDR_PLACEHOLDER}
            if self.master_addr in unusable:
                raise ValueError(
                    f"topology.master_addr={self.master_addr!r} cannot be reached from the other nodes "
                    f"but nnodes={self.nnodes}; set it to node_rank 0's routable address"
                )
        return self


class TargetConfig(StrictModel):
    """The frozen target checkpoint.

    `embedding_key` / `lm_head_key` are required in both modes: DSpark always
    loads the frozen target embedding and lm_head from this checkpoint
    (`specforge/algorithms/model_providers.py`,
    `TargetEmbeddingsAndHead.from_pretrained`). DeepSeek-V4's native names are
    `embed.weight` / `head.weight`, not HF's `model.embed_tokens.weight` /
    `lm_head.weight` defaults, so they must be set explicitly.
    """

    model_path: str
    snapshot_hash: Optional[str] = None
    tokenizer_path: Optional[str] = None
    dtype: Literal["bfloat16"] = "bfloat16"
    embedding_key: str = "embed.weight"
    lm_head_key: str = "head.weight"
    mask_token_id: Optional[int] = 128799
    trust_remote_code: bool = True


class DraftConfig(StrictModel):
    """Draft model architecture and how its weights start out.

    `init` selects the warm start that `training/dspark_v4/init_from_target.py`
    builds during the workflow's `init` stage:

    - `from_target` copies the target's own layers 40-42 into the three mtp
      stages plus an identity `main_proj`, with fresh markov/confidence heads.
      Structurally warm, but functionally equivalent to scratch — the
      DSpark-specific machinery contributes nothing at step 0.
    - `from_official` loads the official drafter's trained `mtp.*` weights.
      The upstream script marks it "validation gates only": it is how a
      reference accept-length baseline is produced, never a training start.
    - `random` skips weight copying, allowing draft depth and MoE width to
      differ from the target while reusing the same captured feature layers.

    Setting `checkpoint_path` explicitly skips the init stage and uses that
    directory as-is (a resumed or externally prepared warm start).
    DFlash defaults to random initialization and supports a weights-only warm
    start via `checkpoint_path`; target-copy initialization is DSpark-only.
    """

    algorithm: Literal["dspark", "dflash"] = "dspark"
    architecture: Literal["deepseek_v4_dspark_draft", "dflash"] = "deepseek_v4_dspark_draft"
    init: Literal["from_target", "from_official", "random"] = "from_target"
    config_path: str
    checkpoint_path: Optional[str] = None
    main_proj_init: Literal["identity-last", "average"] = "identity-last"
    seed: int = 42


class DataConfig(StrictModel):
    """Offline feature directory and the source corpus recorded for
    provenance."""

    max_length: Optional[int] = Field(default=None, gt=0)
    chat_template: str
    train_data_path: Optional[str] = None
    hidden_states_path: Optional[str] = None
    is_preformatted: bool = False


class TrainingConfig(StrictModel):
    strategy: Literal["dspark", "dflash"] = "dspark"
    role: Literal["auto", "all", "both"] = "both"
    num_epochs: Optional[int] = None
    max_steps: Optional[int] = None
    batch_size: int = 1
    num_anchors: Optional[int] = None
    loss_decay_gamma: Optional[float] = None
    objective_chunk_blocks: int = Field(128, ge=0, strict=True)
    accumulation_steps: int
    learning_rate: float
    max_grad_norm: float
    lr_warmup_ratio: float
    save_interval: int
    log_interval: int = 50
    # One DSpark-V4 checkpoint measured 259 GB (a 39.7 GB shared payload plus
    # eight per-rank files carrying fp32 Adam state for 19.85B parameters), so
    # an unbounded run fills the filesystem. SpecForge's own default keeps
    # everything; bound it here and let callers raise it deliberately.
    max_checkpoints: int = 3
    resume_from: Optional[str] = None
    fsdp_sharding: Literal["FULL_SHARD", "SHARD_GRAD_OP"] = "FULL_SHARD"
    fsdp_no_sync_grad_accum: bool = False
    # Park the fp32 Adam master copy and its moments on CPU. AdamW allocates
    # exp_avg/exp_avg_sq on the master's device, so this moves 12 bytes/param
    # off the accelerator — ~29.6 GB per rank for the 19.85B DSpark-V4 draft
    # under FULL_SHARD across 8 ranks. The optimizer step then runs on CPU and
    # copies back, so it trades step time for headroom.
    optimizer_cpu_offload: bool = False
    attention_backend: Literal["native", "flex_attention", "eager", "sdpa"] = "native"
    dataloader_num_workers: int = 8
    dspark_ce_loss_alpha: Optional[float] = None
    dspark_l1_loss_alpha: Optional[float] = None
    dspark_confidence_head_alpha: Optional[float] = None


class CaptureConfig(StrictModel):
    """Capture settings recorded with the offline training recipe."""

    aux_layer_ids: List[int]
    context_length: Optional[int] = Field(default=None, gt=0)
    server_urls: Optional[List[str]] = None
    tp_size: int = Field(default=8, gt=0)
    batch_size: int = Field(default=1, gt=0)
    num_replicas: int = Field(default=1, ge=1, le=3333)
    replica_limit: int | None = Field(default=None, ge=0)
    prefill_tokens: int = Field(default=32768, gt=0)
    startup_timeout: float = Field(default=1800, gt=0)
    request_timeout: float = Field(default=1800, gt=0)
    mem_fraction_static: float = Field(default=0.85, gt=0, lt=1)
    num_samples: Optional[int] = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _validate_non_empty(self):
        if not self.aux_layer_ids:
            raise ValueError("capture.aux_layer_ids must not be empty")
        if self.server_urls is not None and not self.server_urls:
            raise ValueError("capture.server_urls must not be an empty list; omit it for offline mode")
        return self


class ExportConfig(StrictModel):
    """HF draft export, optionally bundled into the official serving layout.

    `hf` supports custom draft architectures for reloading in SpecForge;
    it is not a SGLang serving bundle. `official_bundle` additionally merges
    the trained weights into `target.model_path`'s exact serving layout and
    requires matching architecture and DSpark settings.
    DFlash can use `sglang` for an HF export with normalized serving metadata;
    it does not bundle the target model or configure a rollout engine.

    Leave `output_dir` unset to get `<run.output_dir>/artifacts`; the default is
    filled in by `SpecforgeWorkflowConfig._resolve_export_output_dir`, which is
    the only scope that can see both blocks.
    """

    output_dir: Optional[str] = None
    format: Literal["hf", "sglang", "official_bundle"] = "official_bundle"


class TrackingConfig(StrictModel):
    """A rank-zero journal consumed by the external experiment owner."""

    jsonl_path: str = Field(min_length=1)
    attempt_id: str = Field(min_length=1)


class SpecforgeWorkflowConfig(StrictModel):
    mode: Literal["offline"] = "offline"
    # Accept empty transport fields from older serialized offline recipes.
    shared_dir: None = None
    run: RunConfig
    topology: TopologyConfig
    target: TargetConfig
    draft: DraftConfig
    data: DataConfig
    data_preparation: DataPreparation | None = None
    training: TrainingConfig
    tracking: Optional[TrackingConfig] = None
    capture: CaptureConfig
    export: ExportConfig = Field(default_factory=ExportConfig)
    mooncake: None = None

    @model_validator(mode="before")
    @classmethod
    def _dflash_defaults(cls, value: Any) -> Any:
        if not isinstance(value, dict) or not isinstance(value.get("draft"), dict):
            return value
        if value["draft"].get("algorithm") != "dflash":
            return value
        value = copy.deepcopy(value)
        # Keep legacy Qwen defaults when validating before the checkpoint is
        # mounted. The driver always checks keys against the actual target.
        model_type = "qwen3_5"
        target = value.get("target")
        if isinstance(target, dict) and not {"embedding_key", "lm_head_key"} <= target.keys():
            model_path = target.get("model_path")
            if isinstance(model_path, str) and (path := Path(model_path) / "config.json").is_file():
                model_type = json.loads(path.read_text()).get("model_type")
        defaults = {
            "draft": {"architecture": "dflash", "init": "random"},
            "target": {**dflash_target_keys(model_type), "mask_token_id": None},
            "training": {"strategy": "dflash", "attention_backend": "flex_attention"},
            "export": {"format": "hf"},
        }
        for section, fields in defaults.items():
            block = value.setdefault(section, {})
            if not isinstance(block, dict):
                continue
            for key, default in fields.items():
                block.setdefault(key, default)
        return value

    @model_validator(mode="after")
    def _validate_algorithm(self):
        algorithm = self.draft.algorithm
        expected_architecture = "dflash" if algorithm == "dflash" else "deepseek_v4_dspark_draft"
        if self.training.strategy != algorithm or self.draft.architecture != expected_architecture:
            raise ValueError("draft.algorithm, draft.architecture and training.strategy must agree")
        losses = (
            self.training.dspark_ce_loss_alpha,
            self.training.dspark_l1_loss_alpha,
            self.training.dspark_confidence_head_alpha,
        )
        if algorithm == "dflash":
            if self.draft.init != "random":
                raise ValueError("DFlash requires draft.init=random; use draft.checkpoint_path for a warm start")
            if self.training.attention_backend == "native":
                raise ValueError("DFlash requires attention_backend=flex_attention, sdpa or eager")
            if self.export.format == "official_bundle":
                raise ValueError("DFlash export supports hf or sglang, not a DSpark official_bundle")
            if any(loss is not None for loss in losses):
                raise ValueError("DSpark loss weights do not apply to DFlash")
        else:
            if any(loss is None for loss in losses):
                raise ValueError("DSpark requires all three dspark_*_loss_alpha weights")
            if self.export.format == "sglang":
                raise ValueError("DSpark-V4 serving requires export.format=official_bundle")
        return self

    @model_validator(mode="after")
    def _resolve_export_output_dir(self):
        """Derive `export.output_dir` from `run.output_dir` when unset.

        Both are absolute paths on the training host, and the export artifacts
        belong to the run that produced them — so the common case is one path,
        written once. Assignment here does not re-trigger validation
        (`validate_assignment` is off), so there is no recursion.
        """
        for label, value in (("run.output_dir", self.run.output_dir), ("export.output_dir", self.export.output_dir)):
            if value and _UNEXPANDED_PLACEHOLDER.search(value):
                raise ValueError(
                    f"{label}={value!r} contains an unexpanded placeholder. YAML does not interpolate, so "
                    f"this would be used verbatim as a directory name. Write the path out, or drop "
                    f"`export.output_dir` to get <run.output_dir>/artifacts."
                )
        if self.export.output_dir is None:
            self.export.output_dir = os.path.join(self.run.output_dir, "artifacts")
        return self

    @model_validator(mode="after")
    def _validate_resume_vs_checkpoint(self):
        if self.training.resume_from and self.draft.checkpoint_path:
            raise ValueError(
                "training.resume_from and draft.checkpoint_path are mutually exclusive in SpecForge "
                "(specforge/config/schema.py) — precise resume restores optimizer/scheduler/RNG state "
                "from a run's own checkpoint, while checkpoint_path is a weights-only warm start"
            )
        return self

    @model_validator(mode="after")
    def _validate_mode_data_source(self):
        if not self.data.hidden_states_path:
            raise ValueError("offline training requires data.hidden_states_path")
        if self.data_preparation is None and (self.data.max_length is None or self.capture.context_length is None):
            raise ValueError("precomputed features require data.max_length and capture.context_length")
        if self.capture.server_urls is not None:
            raise ValueError("capture.server_urls is online-only")
        return self
