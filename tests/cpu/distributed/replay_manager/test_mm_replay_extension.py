# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU tests for P1-G frozen visual-embedding replay extensions."""

from __future__ import annotations

import hashlib
import unittest
from types import SimpleNamespace

from relax.distributed.replay_manager.mm_cache_policy import (
    MMCacheKeySpec,
    MMReplayModelProfile,
    MMReplayStage,
    PreProjectorEmbeddingCache,
    build_scoped_media_key,
    register_mm_model_profile,
    resolve_mm_replay_stage,
    supported_mm_embedding_widths,
    validate_mm_model_config,
)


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


class TestMMReplayExtension(unittest.TestCase):
    def test_stage_resolution_for_frozen_vs_trainable_projector(self) -> None:
        both_frozen = SimpleNamespace(
            freeze_vision_model=True,
            freeze_vision_projection=True,
            mm_replay_allow_trainable_projector=False,
        )
        self.assertEqual(resolve_mm_replay_stage(both_frozen), MMReplayStage.POST_PROJECTOR)

        trainable_proj_opt_in = SimpleNamespace(
            freeze_vision_model=True,
            freeze_vision_projection=False,
            mm_replay_allow_trainable_projector=True,
        )
        self.assertEqual(resolve_mm_replay_stage(trainable_proj_opt_in), MMReplayStage.PRE_PROJECTOR)

        # Without opt-in flag, trainable projector is rejected (backward compatibility).
        trainable_proj_no_opt_in = SimpleNamespace(
            freeze_vision_model=True,
            freeze_vision_projection=False,
            mm_replay_allow_trainable_projector=False,
        )
        with self.assertRaises(ValueError):
            resolve_mm_replay_stage(trainable_proj_no_opt_in)

        # Unfrozen vision encoder is always rejected.
        unfrozen_vit = SimpleNamespace(
            freeze_vision_model=False,
            freeze_vision_projection=True,
            mm_replay_allow_trainable_projector=True,
        )
        with self.assertRaises(ValueError):
            resolve_mm_replay_stage(unfrozen_vit)

    def test_model_config_validation_and_deepstack_rejection(self) -> None:
        # Original Qwen3.5 MoE passes without extended flag.
        q35 = _make_hf_config(model_type="qwen3_5_moe", out_hidden_size=2048, vision_hidden_size=1152)
        prof = validate_mm_model_config(q35, stage=MMReplayStage.POST_PROJECTOR, allow_extended_models=False)
        self.assertEqual(prof.post_projector_width, 2048)

        # Extended Qwen4-35B-A3B (model_type='qwen4_moe') and Qwen3.5 dense (4B and 9B).
        q4_moe = _make_hf_config(model_type="qwen4_moe", out_hidden_size=2048, vision_hidden_size=1152)
        prof_q4 = validate_mm_model_config(q4_moe, stage=MMReplayStage.POST_PROJECTOR, allow_extended_models=True)
        self.assertIn(2048, prof_q4.post_projector_widths)
        prof_q4_pre = validate_mm_model_config(q4_moe, stage=MMReplayStage.PRE_PROJECTOR, allow_extended_models=True)
        self.assertIn(1152, prof_q4_pre.widths_for_stage(MMReplayStage.PRE_PROJECTOR))

        q35_4b = _make_hf_config(model_type="qwen3_5", out_hidden_size=2560, vision_hidden_size=1024)
        q35_9b = _make_hf_config(model_type="qwen3_5", out_hidden_size=4096, vision_hidden_size=1152)
        with self.assertRaises(ValueError):
            validate_mm_model_config(q35_4b, stage=MMReplayStage.POST_PROJECTOR, allow_extended_models=False)
        prof_4b = validate_mm_model_config(q35_4b, stage=MMReplayStage.POST_PROJECTOR, allow_extended_models=True)
        self.assertIn(2560, prof_4b.post_projector_widths)
        prof_9b = validate_mm_model_config(q35_9b, stage=MMReplayStage.PRE_PROJECTOR, allow_extended_models=True)
        self.assertIn(1152, prof_9b.widths_for_stage(MMReplayStage.PRE_PROJECTOR))

        # DeepStack remains strictly rejected (e.g. Qwen3-VL-4B with deepstack_visual_indexes=[5, 11, 17]).
        q3vl_ds = _make_hf_config(
            model_type="qwen3_vl",
            out_hidden_size=2560,
            vision_hidden_size=1024,
            deepstack_visual_indexes=[5, 11, 17],
        )
        with self.assertRaises(ValueError):
            validate_mm_model_config(q3vl_ds, stage=MMReplayStage.POST_PROJECTOR, allow_extended_models=True)

        # Custom profile registration propagates to supported widths.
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

        # Valid 64-hex SHA256 compatible with MM replay envelope wire format.
        self.assertEqual(len(k_actor), 64)
        self.assertNotEqual(k_actor, k_ref)
        self.assertNotEqual(k_actor, k_v2)
        # Deterministic across repeated calls.
        self.assertEqual(k_actor, build_scoped_media_key(actor_spec))

        # Stochastic augmentation must be rejected.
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

        # Put actor entry (60B) with active lease; ref lookup misses because of namespace isolation.
        key_a = cache.put_and_acquire(spec_a, b"actor-feat-a", nbytes=60, lease_id="lease-1")
        self.assertIsNone(cache.acquire(spec_ref, lease_id="lease-ref"))
        self.assertEqual(cache.acquire(spec_a, lease_id="lease-2"), b"actor-feat-a")

        # Cannot evict spec_a while leases are held -> MemoryError for incoming 60B entry.
        with self.assertRaises(MemoryError):
            cache.put_and_acquire(spec_b, b"actor-feat-b", nbytes=60, lease_id="lease-3")

        # Release both leases on spec_a -> now spec_b evicts spec_a cleanly.
        cache.release(key_a, "lease-1")
        cache.release(key_a, "lease-2")
        key_b = cache.put_and_acquire(spec_b, b"actor-feat-b", nbytes=60, lease_id="lease-3")
        self.assertEqual(cache.used_bytes, 60)
        self.assertEqual(cache.evictions, 1)

        # Namespace clear only removes unleased entries in the target namespace.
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
                        "topk": 3584,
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


if __name__ == "__main__":
    unittest.main()
