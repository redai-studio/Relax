# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Translate Relax workflow configuration into SpecForge's run-config layout.

Offline configuration and the shared model/training fields live here. Online
deployment mapping is loaded only for online runs, so offline training does not
depend on capture transports or their implementation modules.

SpecForge keeps dataloader workers under ``data`` and resume/warmup settings
under ``training``. Draft architecture and initialization are described by the
HF-style draft config file, rather than additional run-config fields.
"""

from typing import Any, Dict, Optional

from examples.specforge.train.schema import SpecforgeWorkflowConfig


class DeepSeekV4DSparkConfigBuilder:
    """Map DSpark/DFlash to SpecForge; retain the historical public class
    name."""

    def __init__(self, config: SpecforgeWorkflowConfig, draft_checkpoint_override: Optional[str] = None):
        self.config = config
        # The warm-start directory produced by the workflow's init stage
        # (`vendor/init_dspark_v4_from_target.py`), which is only known at
        # runtime and therefore cannot come from the user's config.
        self.draft_checkpoint_override = draft_checkpoint_override

    def build(self) -> Dict[str, Any]:
        if self.config.mode == "offline":
            return self._build_offline()
        from examples.specforge.online.config_builder import build_online_config

        return build_online_config(self.config, self._build_common())

    def _build_offline(self) -> Dict[str, Any]:
        """Offline (v1): `local_colocated`, no producer/consumer split.

        `deployment.disaggregated` must be absent entirely — SpecForge rejects
        it unless `deployment.mode == "disaggregated"`. `training.role` is
        deliberately omitted too: a before-validator fills in "all" for
        colocated runs, and any explicit producer/consumer/both value would be
        rejected outside disaggregated mode.
        """
        resolved = self._build_common()
        resolved["data"]["hidden_states_path"] = self.config.data.hidden_states_path
        resolved["deployment"]["mode"] = "local_colocated"
        return resolved

    def _build_common(self) -> Dict[str, Any]:
        """Map fields shared by offline and online training adapters."""
        c = self.config
        resolved = {
            "run_id": c.run.id,
            "output_dir": c.run.output_dir,
            "model": self._build_model(),
            "data": self._build_data(),
            "training": self._build_training(),
            "deployment": {
                "trainer": self._build_trainer(),
            },
        }
        if c.tracking is not None:
            resolved["tracking"] = {"report_to": "jsonl", **c.tracking.model_dump()}
        return resolved

    def _build_trainer(self) -> Dict[str, Any]:
        c = self.config
        return {
            "nnodes": c.topology.nnodes,
            "nproc_per_node": c.topology.nproc_per_node,
            "node_rank": c.topology.node_rank,
            "master_addr": c.topology.master_addr,
            "master_port": c.topology.master_port,
        }

    def _build_model(self) -> Dict[str, Any]:
        c = self.config
        model: Dict[str, Any] = {
            "target_model_path": c.target.model_path,
            "draft_model_config": c.draft.config_path,
            "torch_dtype": c.target.dtype,
            # DSpark always loads the frozen target embedding + lm_head, in
            # both modes; DeepSeek-V4's native key names are not HF's defaults.
            "embedding_key": c.target.embedding_key,
            "lm_head_key": c.target.lm_head_key,
            "mask_token_id": c.target.mask_token_id,
            "trust_remote_code": c.target.trust_remote_code,
        }
        if c.draft.algorithm == "dflash":
            # The pinned backend has optional Liger kernels; never install or
            # enable a new dependency implicitly for this offline adapter.
            model["use_liger_kernel"] = False
            if c.target.mask_token_id is None:
                del model["mask_token_id"]
        draft_checkpoint = self.draft_checkpoint_override or c.draft.checkpoint_path
        if draft_checkpoint is not None:
            model["draft_checkpoint_path"] = draft_checkpoint
        return model

    def _build_data(self) -> Dict[str, Any]:
        c = self.config
        data: Dict[str, Any] = {
            "max_length": c.data.max_length,
            "chat_template": c.data.chat_template,
            "is_preformatted": c.data.is_preformatted,
            "dataloader_num_workers": c.training.dataloader_num_workers,
        }
        return data

    def _build_training(self) -> Dict[str, Any]:
        c = self.config
        training: Dict[str, Any] = {
            "strategy": c.training.strategy,
            "batch_size": c.training.batch_size,
            "objective_chunk_blocks": c.training.objective_chunk_blocks,
            "accumulation_steps": c.training.accumulation_steps,
            "learning_rate": c.training.learning_rate,
            "max_grad_norm": c.training.max_grad_norm,
            "warmup_ratio": c.training.lr_warmup_ratio,
            "save_interval": c.training.save_interval,
            "log_interval": c.training.log_interval,
            "max_checkpoints": c.training.max_checkpoints,
            "fsdp_sharding": c.training.fsdp_sharding,
            "fsdp_no_sync_grad_accum": c.training.fsdp_no_sync_grad_accum,
            "optimizer_cpu_offload": c.training.optimizer_cpu_offload,
            "attention_backend": c.training.attention_backend,
            "seed": c.draft.seed,
        }
        if c.training.strategy == "dspark":
            for key in ("dspark_ce_loss_alpha", "dspark_l1_loss_alpha", "dspark_confidence_head_alpha"):
                training[key] = getattr(c.training, key)
        if c.training.num_epochs is not None:
            training["num_epochs"] = c.training.num_epochs
        if c.training.num_anchors is not None:
            training["num_anchors"] = c.training.num_anchors
        if c.training.loss_decay_gamma is not None:
            training["loss_decay_gamma"] = c.training.loss_decay_gamma
        if c.training.max_steps is not None:
            training["max_steps"] = c.training.max_steps
        if c.training.resume_from is not None:
            training["resume_from"] = c.training.resume_from
        return training
