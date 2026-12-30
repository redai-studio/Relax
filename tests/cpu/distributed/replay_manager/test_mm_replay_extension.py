# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU tests for P1-G frozen visual-embedding replay extensions."""

from __future__ import annotations

import hashlib
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from relax.distributed.replay_manager.config import rollout_kinds
from relax.distributed.replay_manager.mm_cache_policy import (
    _REGISTERED_PROFILES,
    MMCacheKeySpec,
    MMReplayModelProfile,
    MMReplayStage,
    PreProjectorEmbeddingCache,
    build_scoped_media_key,
    register_mm_model_profile,
    resolve_mm_replay_stage,
    supported_mm_embedding_widths,
    uses_pre_projector_vision_cache,
    uses_rollout_mm_reference_replay,
    validate_mm_model_config,
)
from relax.distributed.replay_manager.validation import validate_mm_embedding_replay_args


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _make_hf_config(
    *,
    model_type: str,
    out_hidden_size: int,
    vision_hidden_size: int,
    text_hidden_size: int | None = None,
    spatial_merge_size: int = 2,
    deepstack_visual_indexes: list[int] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        model_type=model_type,
        vision_config=SimpleNamespace(
            out_hidden_size=out_hidden_size,
            hidden_size=vision_hidden_size,
            spatial_merge_size=spatial_merge_size,
            deepstack_visual_indexes=deepstack_visual_indexes,
        ),
        text_config=SimpleNamespace(hidden_size=out_hidden_size if text_hidden_size is None else text_hidden_size),
    )


def _make_online_args(**overrides: object) -> SimpleNamespace:
    base = {
        "hf_checkpoint": "dummy-ckpt",
        "use_rollout_mm_embedding_replay": True,
        "freeze_vision_model": True,
        "freeze_vision_projection": True,
        "mm_replay_allow_trainable_projector": False,
        "mm_replay_allow_extended_models": True,
        "mm_replay_preprocess_version": "v1",
        "mm_replay_max_cache_bytes": 1024 * 1024,
        "fully_async": False,
        "hybrid": False,
        "train_backend": "megatron",
        "colocate": True,
        "context_parallel_size": 1,
        "dynamic_context_parallel": False,
        "bf16": True,
        "multimodal_keys": {"images": "images"},
        "advantage_estimator": "grpo",
        "use_critic": False,
        "rollout_function_path": "relax.engine.rollout.sglang_rollout.generate_rollout",
        "custom_generate_function_path": None,
        "qkv_format": "thd",
    }
    base.update(overrides)
    return SimpleNamespace(**base)


class TestMMReplayExtension(unittest.TestCase):
    def test_stage_resolution_and_rollout_kind_dispatch(self) -> None:
        both_frozen = _make_online_args(freeze_vision_model=True, freeze_vision_projection=True)
        self.assertEqual(resolve_mm_replay_stage(both_frozen), MMReplayStage.POST_PROJECTOR)
        self.assertTrue(uses_rollout_mm_reference_replay(both_frozen))
        self.assertFalse(uses_pre_projector_vision_cache(both_frozen))
        self.assertIn("mm_embedding", rollout_kinds(both_frozen))

        trainable_proj_opt_in = _make_online_args(
            freeze_vision_model=True,
            freeze_vision_projection=False,
            mm_replay_allow_trainable_projector=True,
        )
        self.assertEqual(resolve_mm_replay_stage(trainable_proj_opt_in), MMReplayStage.PRE_PROJECTOR)
        self.assertTrue(uses_pre_projector_vision_cache(trainable_proj_opt_in))
        self.assertFalse(uses_rollout_mm_reference_replay(trainable_proj_opt_in))
        # Actor-side pre-projector caching keeps pixels and does not register SGLang mm_embedding replay.
        self.assertNotIn("mm_embedding", rollout_kinds(trainable_proj_opt_in))

        trainable_proj_no_opt_in = _make_online_args(
            freeze_vision_model=True,
            freeze_vision_projection=False,
            mm_replay_allow_trainable_projector=False,
        )
        with self.assertRaises(ValueError):
            resolve_mm_replay_stage(trainable_proj_no_opt_in)

        unfrozen_vit = _make_online_args(
            freeze_vision_model=False,
            freeze_vision_projection=True,
            mm_replay_allow_trainable_projector=True,
        )
        with self.assertRaises(ValueError):
            resolve_mm_replay_stage(unfrozen_vit)

    def test_model_config_validation_deepstack_and_entry_validation(self) -> None:
        q35 = _make_hf_config(model_type="qwen3_5_moe", out_hidden_size=2048, vision_hidden_size=1152)
        prof = validate_mm_model_config(q35, stage=MMReplayStage.POST_PROJECTOR, allow_extended_models=False)
        self.assertEqual(prof.post_projector_width, 2048)

        # Extended Qwen4-35B-A3B (qwen4_moe), Qwen3.5 dense (4B/9B), and non-DeepStack Qwen3-VL 8B (4096).
        q4_moe = _make_hf_config(model_type="qwen4_moe", out_hidden_size=2048, vision_hidden_size=1152)
        q35_4b = _make_hf_config(model_type="qwen3_5", out_hidden_size=2560, vision_hidden_size=1024)
        q35_9b = _make_hf_config(model_type="qwen3_5", out_hidden_size=4096, vision_hidden_size=1152)
        q3vl_8b = _make_hf_config(model_type="qwen3_vl", out_hidden_size=4096, vision_hidden_size=1280)

        with self.assertRaises(ValueError):
            validate_mm_model_config(q35_4b, stage=MMReplayStage.POST_PROJECTOR, allow_extended_models=False)
        for cfg in (q4_moe, q35_4b, q35_9b, q3vl_8b):
            validate_mm_model_config(cfg, stage=MMReplayStage.POST_PROJECTOR, allow_extended_models=True)
            validate_mm_model_config(cfg, stage=MMReplayStage.PRE_PROJECTOR, allow_extended_models=True)

        # Incompatible models (e.g. KeyeVL2 / qwen3_omni_moe) and DeepStack remain strictly rejected.
        q3vl_ds = _make_hf_config(
            model_type="qwen3_vl",
            out_hidden_size=2560,
            vision_hidden_size=1024,
            deepstack_visual_indexes=[5, 11, 17],
        )
        with self.assertRaises(ValueError):
            validate_mm_model_config(q3vl_ds, stage=MMReplayStage.POST_PROJECTOR, allow_extended_models=True)

        # Custom profile registration propagates cleanly and restores global registry via addCleanup.
        self.addCleanup(_REGISTERED_PROFILES.pop, "custom_vl_test", None)
        register_mm_model_profile(
            MMReplayModelProfile(
                model_type="custom_vl_test",
                post_projector_widths=(3072,),
                pre_projector_widths=(1408,),
            )
        )
        self.assertIn(3072, supported_mm_embedding_widths(stage=MMReplayStage.POST_PROJECTOR))
        self.assertNotIn(1408, supported_mm_embedding_widths(stage=MMReplayStage.POST_PROJECTOR))
        self.assertIn(1408, supported_mm_embedding_widths(stage=MMReplayStage.PRE_PROJECTOR))
        self.assertNotIn(3072, supported_mm_embedding_widths(stage=MMReplayStage.PRE_PROJECTOR))

    def test_validate_mm_embedding_replay_args_entry_point(self) -> None:
        misc_mod = pytest.importorskip("relax.utils.misc", exc_type=ModuleNotFoundError)
        q4_moe = _make_hf_config(model_type="qwen4_moe", out_hidden_size=2048, vision_hidden_size=1152)
        q35_9b = _make_hf_config(model_type="qwen3_5", out_hidden_size=4096, vision_hidden_size=1152)
        q3vl_8b = _make_hf_config(model_type="qwen3_vl", out_hidden_size=4096, vision_hidden_size=1280)
        q3vl_ds = _make_hf_config(
            model_type="qwen3_vl",
            out_hidden_size=2560,
            vision_hidden_size=1024,
            deepstack_visual_indexes=[5, 11, 17],
        )

        for cfg in (q4_moe, q35_9b, q3vl_8b):
            with patch.object(misc_mod, "get_hf_config", return_value=cfg):
                validate_mm_embedding_replay_args(_make_online_args(), is_offline=False)
                validate_mm_embedding_replay_args(
                    _make_online_args(
                        freeze_vision_projection=False,
                        mm_replay_allow_trainable_projector=True,
                    ),
                    is_offline=False,
                )

        with patch.object(misc_mod, "get_hf_config", return_value=q4_moe):
            # CP > 1, dynamic CP, and PP > 1 / VPP > 1 are supported for Qwen-VL unsplit forward.
            validate_mm_embedding_replay_args(
                _make_online_args(
                    context_parallel_size=2,
                    dynamic_context_parallel=True,
                    pipeline_model_parallel_size=2,
                    virtual_pipeline_model_parallel_size=2,
                    colocate=False,
                    fully_async=True,
                    use_dynamic_batch_size=True,
                    true_on_policy_mode=True,
                    kl_coef=0.0,
                    use_kl_loss=False,
                ),
                is_offline=False,
            )
            with self.assertRaises(ValueError):
                validate_mm_embedding_replay_args(_make_online_args(mimo_local_image_cp=True), is_offline=False)
            with self.assertRaises(ValueError):
                validate_mm_embedding_replay_args(
                    _make_online_args(
                        freeze_vision_projection=False,
                        mm_replay_allow_trainable_projector=True,
                        mm_replay_max_cache_bytes=0,
                    ),
                    is_offline=False,
                )
            with self.assertRaises(ValueError):
                validate_mm_embedding_replay_args(
                    _make_online_args(
                        freeze_vision_projection=False,
                        mm_replay_allow_trainable_projector=True,
                        mm_replay_preprocess_version=" ",
                    ),
                    is_offline=False,
                )

        with patch.object(misc_mod, "get_hf_config", return_value=q3vl_ds):
            with self.assertRaises(ValueError):
                validate_mm_embedding_replay_args(_make_online_args(), is_offline=False)

    def test_scoped_media_key_isolates_namespaces_and_rejects_stochastic_aug(self) -> None:
        raw_hash = _sha256_hex("sample-image-bytes")
        actor_spec = MMCacheKeySpec(
            media_hash=raw_hash,
            modality="image",
            grid=(1, 16, 16),
            stage=MMReplayStage.PRE_PROJECTOR,
            namespace="actor",
            model_revision="rev-1",
            preprocess_version="v1",
        )
        ref_spec = MMCacheKeySpec(
            media_hash=raw_hash,
            modality="image",
            grid=(1, 16, 16),
            stage=MMReplayStage.PRE_PROJECTOR,
            namespace="ref",
            model_revision="rev-1",
            preprocess_version="v1",
        )
        v2_spec = MMCacheKeySpec(
            media_hash=raw_hash,
            modality="image",
            grid=(1, 16, 16),
            stage=MMReplayStage.PRE_PROJECTOR,
            namespace="actor",
            model_revision="rev-1",
            preprocess_version="v2",
        )

        k_actor = build_scoped_media_key(actor_spec)
        k_ref = build_scoped_media_key(ref_spec)
        k_v2 = build_scoped_media_key(v2_spec)

        self.assertEqual(len(k_actor), 64)
        self.assertNotEqual(k_actor, k_ref)
        self.assertNotEqual(k_actor, k_v2)
        self.assertEqual(k_actor, build_scoped_media_key(actor_spec))

        stochastic = MMCacheKeySpec(
            media_hash=raw_hash,
            modality="image",
            grid=(1, 16, 16),
            stochastic_augmentation=True,
        )
        with self.assertRaises(ValueError):
            build_scoped_media_key(stochastic)

    def test_pre_projector_cache_leases_lru_eviction_and_namespace_isolation(self) -> None:
        cache = PreProjectorEmbeddingCache(max_bytes=100)
        spec_a = MMCacheKeySpec(
            media_hash=_sha256_hex("img-a"),
            modality="image",
            grid=(1, 8, 8),
            stage=MMReplayStage.PRE_PROJECTOR,
            namespace="actor",
        )
        spec_ref = MMCacheKeySpec(
            media_hash=_sha256_hex("img-a"),
            modality="image",
            grid=(1, 8, 8),
            stage=MMReplayStage.PRE_PROJECTOR,
            namespace="ref",
        )
        spec_b = MMCacheKeySpec(
            media_hash=_sha256_hex("img-b"),
            modality="image",
            grid=(1, 8, 8),
            stage=MMReplayStage.PRE_PROJECTOR,
            namespace="actor",
        )

        key_a = cache.put_and_acquire(spec_a, b"actor-feat-a", nbytes=60, lease_id="lease-1")
        self.assertIsNone(cache.acquire(spec_ref, lease_id="lease-ref"))
        self.assertEqual(cache.acquire(spec_a, lease_id="lease-2"), b"actor-feat-a")

        with self.assertRaises(MemoryError):
            cache.put_and_acquire(spec_b, b"actor-feat-b", nbytes=60, lease_id="lease-3")

        cache.release(key_a, "lease-1")
        cache.release(key_a, "lease-2")
        key_b = cache.put_and_acquire(spec_b, b"actor-feat-b", nbytes=60, lease_id="lease-3")
        self.assertEqual(cache.used_bytes, 60)
        self.assertEqual(cache.evictions, 1)

        cache.release(key_b, "lease-3")
        removed = cache.clear_namespace("actor")
        self.assertEqual(removed, 1)
        self.assertEqual(cache.used_bytes, 0)
        stats = cache.stats()
        self.assertEqual(stats["hits"], 1)
        self.assertEqual(stats["misses"], 1)

    def test_validate_mm_envelope_accepts_scoped_key_and_registered_widths(self) -> None:
        from relax.distributed.replay_manager.ref_data import validate_mm_envelope

        scoped_key = build_scoped_media_key(
            MMCacheKeySpec(
                media_hash=_sha256_hex("qwen3-vl-img"),
                modality="image",
                grid=(1, 16, 16),
                stage=MMReplayStage.POST_PROJECTOR,
                namespace="actor",
            )
        )
        envelope = {
            "version": 1,
            "media": [
                {
                    "hash": scoped_key,
                    "modality": "image",
                    "grid": [1, 16, 16],
                    "lease": "a" * 32,
                    "ref": {
                        "version": 2,
                        "owner": "1" * 16,
                        "run": "2" * 16,
                        "kind": "mm_embedding",
                        "record": "b" * 32,
                        "rows": 64,
                        "layers": 1,
                        "topk": 4096,
                        "codec": "bf16-raw-v1",
                        "tokens": scoped_key,
                        "chunk_rows": 64,
                    },
                }
            ],
        }
        validate_mm_envelope(envelope)
        # Pre-projector widths (e.g. 1280) must be rejected by POST_PROJECTOR wire validation.
        envelope["media"][0]["ref"]["topk"] = 1280
        with self.assertRaises(ValueError):
            validate_mm_envelope(envelope)

    def test_actor_pre_projector_vision_cache_exact_gradients_across_optimizer_step(self) -> None:
        """Exercise install_pre_projector_vision_cache with trainable merger &
        optimizer step."""
        torch = pytest.importorskip("torch")
        from relax.distributed.replay_manager.backend.mm_megatron import install_pre_projector_vision_cache

        class _ToyVision(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.backbone = torch.nn.Linear(8, 16)
                self.merger = torch.nn.Linear(16, 12)
                self.backbone_calls = 0

            def forward(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor) -> tuple[torch.Tensor, list]:
                self.backbone_calls += 1
                h = torch.relu(self.backbone(hidden_states))
                # Simulate 2x2 spatial merge reducing rows by 4.
                h = h.view(-1, 4, 16).mean(dim=1)
                return self.merger(h), []

        class _ToyWrapper(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.vision_model = _ToyVision()
                self.vision_transformer_config = SimpleNamespace(deepstack_visual_indexes=None)

        torch.manual_seed(0)
        ref_model = _ToyWrapper()
        cached_model = _ToyWrapper()
        cached_model.load_state_dict(ref_model.state_dict())

        for m in (ref_model, cached_model):
            for p in m.vision_model.backbone.parameters():
                p.requires_grad_(False)

        args = _make_online_args(
            freeze_vision_model=True,
            freeze_vision_projection=False,
            mm_replay_allow_trainable_projector=True,
            mm_replay_max_cache_bytes=1024 * 1024,
            mm_replay_preprocess_version="v1",
        )
        cache = install_pre_projector_vision_cache(cached_model, args)
        assert cache is not None

        opt_ref = torch.optim.SGD(ref_model.vision_model.merger.parameters(), lr=0.1)
        opt_cached = torch.optim.SGD(cached_model.vision_model.merger.parameters(), lr=0.1)

        img_a = torch.randn(16, 8)  # grid (1, 4, 4) -> 16 patches -> 4 merged tokens
        img_b = torch.randn(16, 8)
        # Batch with duplicate image A (G=2) + image B.
        batch_pix = torch.cat([img_a, img_a, img_b], dim=0)
        batch_grid = torch.tensor([[1, 4, 4], [1, 4, 4], [1, 4, 4]], dtype=torch.long)

        for step in range(2):
            opt_ref.zero_grad()
            opt_cached.zero_grad()
            out_ref, _ = ref_model.vision_model(batch_pix, batch_grid)
            out_cached, _ = cached_model.vision_model(batch_pix, batch_grid)
            torch.testing.assert_close(out_cached, out_ref, atol=0.0, rtol=0.0)

            out_ref.sum().backward()
            out_cached.sum().backward()
            for p_ref, p_cached in zip(
                ref_model.vision_model.merger.parameters(),
                cached_model.vision_model.merger.parameters(),
                strict=True,
            ):
                torch.testing.assert_close(p_cached.grad, p_ref.grad, atol=1e-6, rtol=1e-6)
            opt_ref.step()
            opt_cached.step()

        # Step 0 runs backbone ONCE for deduplicated (A, B); step 1 runs backbone ZERO times (100% cache hit).
        self.assertEqual(cached_model.vision_model.backbone_calls, 1)
        self.assertEqual(cache.stats()["hits"], 3)

    def test_pre_projector_host_metadata_avoids_hot_path_hashing(self) -> None:
        torch = pytest.importorskip("torch")
        from relax.distributed.replay_manager.backend import mm_megatron

        class _ToyVision(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.backbone = torch.nn.Linear(8, 16)
                self.merger = torch.nn.Linear(16, 12)

            def forward(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor) -> tuple[torch.Tensor, list]:
                h = torch.relu(self.backbone(hidden_states)).view(-1, 4, 16).mean(dim=1)
                return self.merger(h), []

        class _ToyModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.vision_model = _ToyVision()
                self.vision_transformer_config = SimpleNamespace(deepstack_visual_indexes=None)

            def forward(self, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor, **_kw: Any) -> torch.Tensor:
                out, _ = self.vision_model(pixel_values, image_grid_thw)
                return out

        model = _ToyModel()
        for p in model.vision_model.backbone.parameters():
            p.requires_grad_(False)

        args = _make_online_args(
            freeze_vision_model=True,
            freeze_vision_projection=False,
            mm_replay_allow_trainable_projector=True,
        )
        mm_megatron.install_pre_projector_vision_cache(model, args)

        pix = torch.randn(16, 8)
        grid = torch.tensor([[1, 4, 4]], dtype=torch.long)
        batch: dict[str, Any] = {
            "tokens": torch.tensor([1, 2, 3, 4], dtype=torch.long),
            "multimodal_train_inputs": {"pixel_values": pix, "image_grid_thw": grid},
        }
        mm_megatron.bind_pre_projector_host_metadata(batch, model)

        with patch.object(mm_megatron, "_hash_pixel_tensor", side_effect=AssertionError("hot-path hash called")):
            out = model(**batch["multimodal_train_inputs"])
        self.assertEqual(tuple(out.shape), (4, 12))

        # Non-input PP/VPP decoder-only chunk (no vision_model, fixed forward args) must
        # never receive unexpected pre-projector metadata kwargs.
        class _DecoderOnlyChunk(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.pre_process = False
                self.vision_model = None

            def forward(self, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor) -> torch.Tensor:
                return pixel_values.sum() + image_grid_thw.sum()

        decoder_chunk = _DecoderOnlyChunk()
        mm_megatron.install_pre_projector_vision_cache(decoder_chunk, args)
        decoder_batch: dict[str, Any] = {
            "tokens": torch.tensor([1, 2, 3, 4], dtype=torch.long),
            "multimodal_train_inputs": {"pixel_values": pix, "image_grid_thw": grid},
        }
        mm_megatron.bind_pre_projector_host_metadata(decoder_batch, decoder_chunk)
        # Strict fixed-signature forward succeeds without TypeError.
        _ = decoder_chunk(**decoder_batch["multimodal_train_inputs"])

        # Mixed image + video batch ordered by input_ids placeholders must avoid hot-path hashing.
        model.image_token_id = 100
        model.video_token_id = 200
        vid_pix = torch.randn(32, 8)  # grid (2, 4, 4) -> 32 patches -> 8 merged tokens
        vid_grid = torch.tensor([[2, 4, 4]], dtype=torch.long)
        mixed_tokens = torch.tensor([1] + [200] * 8 + [2] + [100] * 4 + [3], dtype=torch.long)
        mixed_batch: dict[str, Any] = {
            "unsplit_tokens": mixed_tokens,
            "multimodal_train_inputs": {
                "pixel_values": pix,
                "image_grid_thw": grid,
                "pixel_values_videos": vid_pix,
                "video_grid_thw": vid_grid,
            },
        }
        mm_megatron.bind_pre_projector_host_metadata(mixed_batch, model)
        merged_pix = torch.cat([vid_pix, pix], dim=0)
        merged_grid = torch.cat([vid_grid, grid], dim=0)
        call_kwargs = {
            "pixel_values": merged_pix,
            "image_grid_thw": merged_grid,
            **{
                k: v
                for k, v in mixed_batch["multimodal_train_inputs"].items()
                if k not in ("pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw")
            },
        }
        with patch.object(mm_megatron, "_hash_pixel_tensor", side_effect=AssertionError("mixed hot-path hash called")):
            mixed_out = model(**call_kwargs)
        self.assertEqual(tuple(mixed_out.shape), (12, 12))

    def test_sglang_model_hidden_size_falls_back_to_sglang_get_config_for_qwen4_moe(self) -> None:
        import sys
        import types

        mm_sglang = pytest.importorskip(
            "relax.distributed.replay_manager.backend.mm_sglang", exc_type=ModuleNotFoundError
        )

        fake_server_args = SimpleNamespace(model_path="/models/qwen4_moe", trust_remote_code=True, revision="main")
        fake_runtime_ctx = types.ModuleType("sglang.srt.runtime_context")
        fake_runtime_ctx.get_server_args = lambda: fake_server_args
        fake_hf_cfg = types.ModuleType("sglang.srt.hf_transformers.config")
        called: list[tuple[str, bool, str | None]] = []

        def fake_get_config(model_path: str, *, trust_remote_code: bool = True, revision: str | None = None):
            called.append((model_path, trust_remote_code, revision))
            return SimpleNamespace(text_config=SimpleNamespace(hidden_size=2048))

        fake_hf_cfg.get_config = fake_get_config
        fake_misc = types.ModuleType("relax.utils.misc")
        fake_misc.get_hf_config = lambda _path: (_ for _ in ()).throw(
            ValueError("model type 'qwen4_moe' not recognized by Transformers")
        )

        modules = {
            "sglang": types.ModuleType("sglang"),
            "sglang.srt": types.ModuleType("sglang.srt"),
            "sglang.srt.runtime_context": fake_runtime_ctx,
            "sglang.srt.hf_transformers": types.ModuleType("sglang.srt.hf_transformers"),
            "sglang.srt.hf_transformers.config": fake_hf_cfg,
            "relax.utils.misc": fake_misc,
        }
        with patch.dict(sys.modules, modules):
            self.assertEqual(mm_sglang.model_hidden_size(), 2048)
        self.assertEqual(called, [("/models/qwen4_moe", True, "main")])


if __name__ == "__main__":
    unittest.main()
