# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Relax-owned YAML schema for SpecForge DSpark and offline Qwen DFlash.

This is the user-facing config shape (loaded via `--custom-config-path`,
key `specforge_workflow`). It intentionally does NOT mirror SpecForge's own
`specforge.config.schema.Config` field layout — that mapping happens in
`config_builder.py`. Field names here are grouped by the semantics a Relax
user cares about (target/draft/data/training/capture/transport/export);
`DeepSeekV4DSparkConfigBuilder` is responsible for translating
them into SpecForge's real, differently-nested schema paths.

Two modes:

- `mode: offline` (v1) — features are captured to disk ahead of time and the
  trainer reads them from `data.hidden_states_path`. SpecForge derives
  `Config.mode == "offline"` from that field alone, which unlocks
  `deployment.mode: local_colocated` (no producer/consumer split, no Mooncake,
  no capture endpoints).
- `mode: online` — features stream from a live capture producer through a feature
  store, and training runs as Relax's optional `draft` role alongside RL. The
  transport is *derived* from which block is filled in: `shared_dir:` for a shared
  POSIX directory through an optional online adapter) or `mooncake:`
  for the RDMA store (config path only). Never declared twice — see
  `SpecforgeWorkflowConfig.transport`.
"""

import copy
import os
import re
from typing import Any, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# Sentinel used by the shipped multi-node example config. Rejected outright so
# a copied-but-unedited config fails at validation instead of at rendezvous.
_MASTER_ADDR_PLACEHOLDER = "REPLACE_WITH_NODE0_IP"
_UNEXPANDED_PLACEHOLDER = re.compile(r"\$\{[^}]*\}|\$[A-Za-z_][A-Za-z0-9_]*")


class RunConfig(StrictModel):
    id: str
    output_dir: str
    # Which stages `SpecForgeWorkflow.run()` executes. Separating them matches
    # the backend interface in the design doc (train / export / validate are
    # distinct operations) and lets a smoke run stop after training instead of
    # paying the bundler's shard merge.
    stages: List[Literal["init", "train", "export"]] = ["init", "train", "export"]


class TopologyConfig(StrictModel):
    """Trainer process-group topology (-> SpecForge `deployment.trainer.*`).

    Offline Ray launchers are placed by `SpecForgeOfflineBackend`; each node's
    Runner invokes SpecForge's torchrun supervisor with its node rank. The
    backend resolves rendezvous from the actual placement. Direct
    `train_offline.py` launches instead require manual fan-out and an explicit
    master address. Online consumers are placed as individual Ray actors by
    `DraftConsumerGroup`.
    """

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

    `init` selects the warm start that `scripts/init_dspark_v4_from_target.py`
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
    """Training corpus.

    `hidden_states_path` (offline) and `train_data_path` (online) are the two
    mutually exclusive data sources — SpecForge requires exactly one of
    `train_data_path` / `prompts_path` / `hidden_states_path`, and it is
    `hidden_states_path` that makes `Config.mode` resolve to "offline". In
    offline mode `train_data_path` is still recorded: the capture step consumed
    it, so keeping it makes the produced features auditable.
    """

    max_length: int
    chat_template: str
    train_data_path: Optional[str] = None
    hidden_states_path: Optional[str] = None
    is_preformatted: bool = False


class TrainingConfig(StrictModel):
    strategy: Literal["dspark", "dflash"] = "dspark"
    role: Literal["auto", "all", "both", "producer", "consumer"] = "both"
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
    """Feature capture.

    `aux_layer_ids` is required in both modes: offline it drives the batch
    capture job, online it maps to `model.aux_hidden_state_layer_ids`. It must
    equal `dflash_config.target_layer_ids` in the draft config JSON, because
    that is what sizes `DSparkV4DraftModel.main_proj`
    (`in_features = len(target_layer_ids) * hidden_size`).

    `server_urls` is online-only (live capture endpoints). `tp_size` /
    `batch_size` / `num_samples` configure the offline batch capture job.
    """

    aux_layer_ids: List[int]
    context_length: int
    server_urls: Optional[List[str]] = None
    tp_size: int = 8
    batch_size: int = 1
    num_samples: Optional[int] = None

    @model_validator(mode="after")
    def _validate_non_empty(self):
        if not self.aux_layer_ids:
            raise ValueError("capture.aux_layer_ids must not be empty")
        if self.server_urls is not None and not self.server_urls:
            raise ValueError("capture.server_urls must not be an empty list; omit it for offline mode")
        return self


class MooncakeConfig(StrictModel):
    """External-capture online feature transfer.

    SpecForge's own `Config` (`schema.py`, `_validate_run_structure`) requires
    `deployment.disaggregated.backend=mooncake` whenever `mode=="online"` (i.e.
    whenever `data.hidden_states_path` is unset, which is always true here —
    this project always captures live from a running SGLang target). There is
    therefore no `shared_dir` escape hatch for smoke testing in this topology,
    unlike an earlier design draft assumed — `backend` is always `"mooncake"`.
    (`shared_dir` only validates for `managed_local` / single-node topologies
    where SpecForge launches its own local Mooncake + capture servers instead
    of pointing at externally-run ones — see `config_builder.py` module
    docstring for why that's a materially simpler Phase 4 first-smoke-test
    option worth reconsidering before committing to hand-rolled external
    capture.)
    """

    backend: Literal["mooncake"] = "mooncake"
    mooncake_metadata_server: str
    mooncake_master_server_addr: str
    mooncake_local_hostname: str
    mooncake_protocol: Literal["tcp", "rdma"] = "tcp"
    in_flight_high_watermark: int
    in_flight_low_watermark: int

    @model_validator(mode="after")
    def _validate_mooncake_endpoints(self):
        if self.mooncake_local_hostname == "127.0.0.1":
            raise ValueError(
                "mooncake_local_hostname must not be 127.0.0.1 — trainer-side get_into would hit "
                "the container bridge address instead of a routable interface"
            )
        if self.in_flight_low_watermark >= self.in_flight_high_watermark:
            raise ValueError("in_flight_low_watermark must be < in_flight_high_watermark")
        return self


class SharedDirConfig(StrictModel):
    """Online feature transport over a shared POSIX directory.

    This is the cheap path the design doc's transport section underestimated:
    SpecForge already ships `SharedDirFeatureStore`
    (`specforge/runtime/data_plane/disaggregated.py`) and `StreamingRefChannel`,
    so no store and no channel have to be written. Mooncake is required only by
    SpecForge's *deployment* layer, which embedding the library bypasses.

    `root` holds the feature blobs (one file per sample/generation) and
    `control_dir` the refs JSONL plus its sidecars, the per-rank inboxes, and the
    SQLite ack ledger. Both must be visible to the capture producer and every
    consumer rank — the inboxes in particular are opened as local paths by each
    rank and are not injectable.
    """

    root: str
    control_dir: str
    # Must each be >= the consumer quantum (dp_size * batch_size *
    # accumulation_steps); the producer asserts it at startup, because the
    # alternative is a silent deadlock (the distributor only dispatches whole
    # windows).
    in_flight_high_watermark: int = 512
    in_flight_low_watermark: int = 256
    # "strict" refuses to put two policy versions in one optimizer window.
    # SpecForge reads no version field at all, so this is the only staleness
    # control that exists.
    staleness_policy: Literal["strict", "off"] = "strict"
    # None waits forever for features. In RL that is usually right (rollout may
    # stall behind a long actor step); set it to catch a dead capture engine.
    idle_timeout_s: Optional[float] = None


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
    mode: Literal["offline", "online"] = "offline"
    # Online feature transport, *derived* from which block is filled in rather
    # than declared: `mooncake:` -> mooncake, `shared_dir:` -> shared_dir. An
    # explicit knob would be a third source of truth that can disagree with the
    # other two. Read it via `self.transport`; it is unset for offline runs.
    shared_dir: Optional[SharedDirConfig] = None
    run: RunConfig
    topology: TopologyConfig
    target: TargetConfig
    draft: DraftConfig
    data: DataConfig
    training: TrainingConfig
    tracking: Optional[TrackingConfig] = None
    capture: CaptureConfig
    export: ExportConfig = Field(default_factory=ExportConfig)
    mooncake: Optional[MooncakeConfig] = None

    @model_validator(mode="before")
    @classmethod
    def _dflash_defaults(cls, value: Any) -> Any:
        if not isinstance(value, dict) or not isinstance(value.get("draft"), dict):
            return value
        if value["draft"].get("algorithm") != "dflash":
            return value
        value = copy.deepcopy(value)
        defaults = {
            "draft": {"architecture": "dflash", "init": "random"},
            "target": {
                "embedding_key": "model.embed_tokens.weight",
                "lm_head_key": "lm_head.weight",
                "mask_token_id": None,
            },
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
            if self.mode != "offline":
                raise ValueError("DFlash workflow currently supports offline mode only")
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
        if self.mode == "offline":
            if not self.data.hidden_states_path:
                raise ValueError(
                    "mode: offline requires data.hidden_states_path (the directory of captured "
                    "*.ckpt feature files); it is what makes SpecForge resolve Config.mode == 'offline'"
                )
            if self.mooncake is not None:
                raise ValueError(
                    "mooncake is online-only: offline runs use deployment.mode=local_colocated, "
                    "which forbids deployment.disaggregated entirely"
                )
            if self.capture.server_urls is not None:
                raise ValueError("capture.server_urls is online-only; offline capture reads from disk")
            if self.shared_dir is not None:
                raise ValueError("shared_dir is online-only; offline features are read from data.hidden_states_path")
        else:
            if not self.data.train_data_path:
                raise ValueError("mode: online requires data.train_data_path")
            if self.data.hidden_states_path:
                raise ValueError(
                    "mode: online must not set data.hidden_states_path — SpecForge would then derive "
                    "Config.mode == 'offline' and reject the disaggregated online topology"
                )
            if self.mooncake is not None and self.shared_dir is not None:
                raise ValueError(
                    "set exactly one online transport: mooncake.* (RDMA feature store) or "
                    "shared_dir.* (shared POSIX directory). Note the generated SpecForge config carries "
                    "placeholder mooncake_* fields either way, because its Config validator demands them "
                    "for any online run — see config_builder.py."
                )
            if self.mooncake is None and self.shared_dir is None:
                raise ValueError("mode: online requires a feature transport block: either mooncake.* or shared_dir.*")
            if self.mooncake is not None and self.capture.server_urls is None:
                raise ValueError("mooncake transport requires capture.server_urls (the SpecForge capture servers)")
        return self

    @property
    def transport(self) -> Optional[str]:
        """Which online feature transport this config selects.

        Derived, never stored: the presence of `mooncake:` or `shared_dir:` is
        the single source of truth (enforced mutually exclusive above).
        """
        if self.mode == "offline":
            return None
        return "mooncake" if self.mooncake is not None else "shared_dir"

    @model_validator(mode="after")
    def _validate_offline_trainer_topology(self):
        # SpecForge hard-rejects trainer *TP* in offline mode ("offline feature
        # consumers do not implement trainer tensor parallelism; keep
        # training.tp_size=1 so every non-SP rank receives its own data shard",
        # specforge/config/schema.py:912). That constrains the parallelism
        # *kind*, not the node count: offline is pure data parallel over every
        # rank, which is exactly the axis that scales across nodes. SpecForge
        # itself builds a non-standalone torchrun command for nnodes > 1
        # (specforge/launch_plan.py:588-614), so multi-node offline is
        # supported here — but only as a manual fan-out, because the offline
        # path has no cluster scheduler (see train_offline.py).
        if self.mode == "offline" and self.topology.nnodes > 1 and self.training.role not in ("auto", "all", "both"):
            raise ValueError(
                f"mode: offline uses every trainer rank for data parallelism, so training.role must "
                f"stay unset/'both'; got {self.training.role!r}"
            )
        return self
