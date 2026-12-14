# Copyright (c) 2026 Relax Authors. All Rights Reserved.
from __future__ import annotations

import logging
import weakref
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from relax.backends.fsdp import sft as sft_module
from relax.backends.fsdp.arguments import validate_i2i_sft_config
from relax.backends.fsdp.condition_cache import ConditionCacheBinding
from relax.engine.sft.condition_cache import ConditionFieldSpec, ConditionRequest
from relax.engine.sft.condition_tracker import ConditionTracker, compute_past_key_values_bytes
from relax.engine.sft.image import ImageBatchSampler


def test_validate_i2i_sft_config_condition_stage_metrics() -> None:
    base_args = Namespace(
        loss_type="sft",
        task_type="causal_lm",
        generation_task="i2i",
        train_backend="fsdp",
        model_path="/worker/model",
        prompt_data="/worker/data.json",
        i2i_sft_config={"data_root": "/worker", "dataset_size": 8},
        global_batch_size=8,
        rollout_batch_size=8,
        fsdp_trainable_mode="lora",
        lora_rank=32,
        lora_alpha=32,
        model_adapter_path=None,
        num_rollout=4,
        num_epoch=None,
        seed=42,
        num_updates_per_batch=1,
        fsdp_lr_scheduler="constant",
        fsdp_param_dtype="bf16",
        fsdp_reduce_dtype="fp32",
        fsdp_master_dtype=None,
    )
    validate_i2i_sft_config(base_args)
    assert base_args.i2i_sft_config["condition_stage_metrics"] is False

    enabled_args = Namespace(
        **{
            **vars(base_args),
            "i2i_sft_config": {
                "data_root": "/worker",
                "dataset_size": 8,
                "condition_stage_metrics": True,
            },
        }
    )
    validate_i2i_sft_config(enabled_args)
    assert enabled_args.i2i_sft_config["condition_stage_metrics"] is True

    for invalid in (0, 1, "true", None):
        bad_args = Namespace(
            **{
                **vars(base_args),
                "i2i_sft_config": {
                    "data_root": "/worker",
                    "dataset_size": 8,
                    "condition_stage_metrics": invalid,
                },
            }
        )
        with pytest.raises(ValueError, match="condition_stage_metrics"):
            validate_i2i_sft_config(bad_args)

    unknown_args = Namespace(
        **{
            **vars(base_args),
            "i2i_sft_config": {
                "data_root": "/worker",
                "dataset_size": 8,
                "unknown_option": 1,
            },
        }
    )
    with pytest.raises(ValueError, match="Unknown i2i_sft_config keys.*unknown_option"):
        validate_i2i_sft_config(unknown_args)


def test_compute_past_key_values_bytes_deduplicates_shared_storage() -> None:
    assert compute_past_key_values_bytes(None) == 0
    assert ConditionTracker.compute_kv_bytes(None) == 0

    kv_k = torch.ones((1, 8, 16, 128), dtype=torch.bfloat16)
    kv_v = torch.ones((1, 8, 16, 128), dtype=torch.bfloat16)
    single_bytes = 1 * 8 * 16 * 128 * 2
    assert compute_past_key_values_bytes([(kv_k, kv_v)]) == single_bytes * 2
    assert compute_past_key_values_bytes([(kv_k, kv_k)]) == single_bytes

    backing = torch.ones((2, 8, 16, 128), dtype=torch.bfloat16)
    view_k, view_v = backing[0], backing[1]
    assert view_k.untyped_storage().data_ptr() == view_v.untyped_storage().data_ptr()
    assert compute_past_key_values_bytes([(view_k, view_v)]) == backing.untyped_storage().nbytes()

    layered = SimpleNamespace(layers=[SimpleNamespace(keys=view_k, values=view_v)])
    assert compute_past_key_values_bytes(layered) == backing.untyped_storage().nbytes()

    legacy_cache = SimpleNamespace(key_cache=[kv_k], value_cache=[kv_v])
    assert compute_past_key_values_bytes(legacy_cache) == single_bytes * 2
    assert compute_past_key_values_bytes({"k": kv_k, "v": kv_v}) == single_bytes * 2

    with pytest.raises(TypeError, match="Unsupported past_key_values type"):
        compute_past_key_values_bytes(object())


def test_condition_tracker_cpu_stages_transfers_encodes_and_stats() -> None:
    tracker = ConditionTracker(rank=0, world_size=2)
    tracker.begin_step(0, torch.device("cpu"))
    tracker.begin_micro(0)
    tracker.add_host_time("sample_preprocess_ms", 1.5)

    bf16_tensor = torch.ones((32, 64), dtype=torch.bfloat16)
    int64_tensor = torch.ones((1, 20), dtype=torch.int64)
    ref_bf16 = weakref.ref(bf16_tensor)

    with tracker.host_stage("ref_image_preprocess_ms"):
        tracker.record_transfer("ref_pixel_values", bf16_tensor)
        tracker.record_transfer("prefix_input_ids", (int64_tensor,))
        tracker.record_transfer("target_input_latents", int64_tensor, eligible=False)

    for _ in range(2):
        with tracker.gpu_stage("ref_vae_encode_ms"):
            tracker.record_encode("ref_vae_encode", 1, {"edit_latents_bytes": 512})
    tracker.record_encode("gen_vision_encode", 1, eligible=False)
    with tracker.gpu_stage("dit_forward_ms"):
        pass

    tracker.begin_micro(1)
    with tracker.gpu_stage("ref_vae_encode_ms"):
        tracker.record_encode("ref_vae_encode", 1, {"edit_latents_bytes": 256})

    tracker.end_micro()
    with tracker.gpu_stage("optimizer_ms"):
        pass

    alloc, reserved = tracker.consume_step_memory(torch.device("cpu"))
    assert (alloc, reserved) == (0, 0)
    step0 = tracker.end_step(0, data_wait_seconds=0.002, train_seconds=0.025)

    del bf16_tensor
    assert ref_bf16() is None

    assert step0["step"] == 0
    assert step0["stage_timings_ms"]["sample_preprocess_ms"] == pytest.approx(1.5)
    assert step0["stage_timings_ms"]["data_wait_ms"] == pytest.approx(2.0)
    assert step0["stage_timings_ms"]["train_ms"] == pytest.approx(25.0)
    for stage in ("ref_image_preprocess_ms", "ref_vae_encode_ms", "dit_forward_ms", "optimizer_ms"):
        assert step0["stage_timings_ms"][stage] >= 0.0
    assert step0["encode_calls"] == {"ref_vae_encode": 3, "gen_vision_encode": 1}
    assert step0["encode_items"] == {"ref_vae_encode": 3, "gen_vision_encode": 1}
    assert step0["condition_encode_calls"] == 3
    assert step0["transfer_calls"] == {
        "ref_pixel_values": 1,
        "prefix_input_ids": 1,
        "target_input_latents": 1,
    }
    assert step0["transfer_bytes"] == {
        "ref_pixel_values": 32 * 64 * 2,
        "prefix_input_ids": 20 * 8,
        "target_input_latents": 20 * 8,
    }
    assert step0["condition_transfer_bytes"] == 32 * 64 * 2 + 20 * 8
    assert step0["feature_bytes"] == {"edit_latents_bytes": 1280}
    assert step0["cpu_rss_bytes"] > 0
    assert step0["cpu_peak_rss_bytes"] >= step0["cpu_rss_bytes"]

    summary = tracker.stats()
    assert summary["steps"] == 1
    assert summary["feature_bytes_max"] == {"edit_latents_bytes": 1024}
    assert summary["encode_calls"] == {"ref_vae_encode": 3, "gen_vision_encode": 1}
    assert summary["encode_items"] == {"ref_vae_encode": 3, "gen_vision_encode": 1}
    assert summary["condition_encode_calls"] == 3
    assert summary["condition_transfer_bytes"] == 32 * 64 * 2 + 20 * 8
    assert summary["transfer_bytes"]["ref_pixel_values"] == 32 * 64 * 2
    assert summary["cpu_peak_rss_bytes"] == step0["cpu_peak_rss_bytes"]

    with pytest.raises(TypeError, match="eligible"):
        tracker.record_encode("ref_vae_encode", 1, eligible=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="eligible"):
        tracker.record_transfer("ref_pixel_values", int64_tensor, eligible=0)  # type: ignore[arg-type]


def test_gpu_events_and_peak_memory_watermarks(monkeypatch: pytest.MonkeyPatch) -> None:
    tracker = ConditionTracker(rank=0, world_size=1)
    tracker._cuda_available = True

    state = {"alloc": 5000, "reserved": 8000, "resets": 0, "syncs": 0, "events_created": 0}

    class FakeEvent:
        def __init__(self, enable_timing: bool = False) -> None:
            assert enable_timing is True
            state["events_created"] += 1
            self.recorded = 0

        def record(self) -> None:
            self.recorded += 1

        def elapsed_time(self, other: FakeEvent) -> float:
            assert self.recorded > 0 and other.recorded > 0
            return 3.25

    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _dev=None: state.__setitem__("syncs", state["syncs"] + 1))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _dev=None: state["alloc"])
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda _dev=None: state["reserved"])

    def fake_reset(_dev: object = None) -> None:
        state["resets"] += 1
        state["alloc"] = 0
        state["reserved"] = 0

    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", fake_reset)

    cuda_dev = torch.device("cuda", 0)
    tracker.begin_step(0, cuda_dev)
    assert state["resets"] == 1
    assert (tracker.max_allocated, tracker.max_reserved) == (5000, 8000)

    tracker.begin_micro(0)
    for _ in range(2):
        with tracker.gpu_stage("ref_vae_encode_ms"):
            pass
    tracker.end_micro()
    with tracker.gpu_stage("optimizer_ms"):
        pass

    created_after_step0 = state["events_created"]
    assert created_after_step0 == 6

    state["alloc"] = 3000
    state["reserved"] = 6000
    step0 = tracker.end_step(0, data_wait_seconds=0.001, train_seconds=0.010)
    assert state["syncs"] == 1
    assert step0["stage_timings_ms"]["ref_vae_encode_ms"] == pytest.approx(6.5)
    assert step0["stage_timings_ms"]["optimizer_ms"] == pytest.approx(3.25)
    assert step0["step_peak_allocated_bytes"] == 3000
    assert step0["step_peak_reserved_bytes"] == 6000
    assert step0["lifetime_peak_allocated_bytes"] == 5000
    assert step0["lifetime_peak_reserved_bytes"] == 8000

    tracker.begin_step(1, cuda_dev)
    tracker.begin_micro(0)
    for _ in range(2):
        with tracker.gpu_stage("ref_vae_encode_ms"):
            pass
    assert state["events_created"] == created_after_step0
    state["alloc"] = 7000
    state["reserved"] = 9000
    step1 = tracker.end_step(1, data_wait_seconds=0.001, train_seconds=0.010)
    assert step1["step_peak_allocated_bytes"] == 7000
    assert step1["lifetime_peak_allocated_bytes"] == 7000
    assert tracker.stats()["peak_allocated_bytes"] == 7000
    assert tracker.stats()["peak_reserved_bytes"] == 9000


def test_sensenova_pipeline_units_instrumentation_with_tracker(tmp_path: Path) -> None:
    pytest.importorskip("torchvision")
    from PIL import Image
    from tokenizers.pre_tokenizers import ByteLevel
    from transformers import Qwen2Tokenizer

    from relax.models.sensenova.adapter import SenseNovaSFTAdapter, SenseNovaSFTModel, configure_attention
    from relax.models.sensenova.model import SenseNovaU1DiT
    from relax.models.sensenova.pipeline import SenseNovaU1ImagePipeline
    from relax.models.sensenova.processing import IMG_CONTEXT_TOKEN, IMG_END_TOKEN, IMG_START_TOKEN

    configure_attention("torch")
    device = torch.device("cpu")
    dtype = torch.float32

    tokens = sorted(ByteLevel.alphabet()) + [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        IMG_START_TOKEN,
        IMG_END_TOKEN,
        IMG_CONTEXT_TOKEN,
    ]
    vocab = dict(zip(tokens, range(len(tokens)), strict=True))
    (tmp_path / "vocab.json").write_text("{}", encoding="utf-8")
    (tmp_path / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
    tokenizer = Qwen2Tokenizer(vocab=vocab, merges=[])
    tokenizer.add_special_tokens({"additional_special_tokens": tokens[-5:]})

    pipe = SenseNovaU1ImagePipeline(device=device, torch_dtype=dtype)
    pipe.dit = SenseNovaU1DiT(
        vocab_size=len(tokenizer),
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        pad_token_id=0,
        vision_hidden_size=64,
    ).to(device=device, dtype=dtype)
    pipe.tokenizer = tokenizer
    pipe.scheduler.set_timesteps(1000, training=True)
    pipe.freeze_except([])

    adapter = SenseNovaSFTAdapter()
    model = SenseNovaSFTModel(pipe, training_mode="lora", prefix_gradient_checkpointing=False)
    model._condition_config = {"max_pixels": 65536, "condition_stage_metrics": True}
    model._condition_model_path = str(tmp_path)
    tracker = ConditionTracker(rank=0, world_size=1)
    adapter.bind_tracker(model, tracker)
    cache = ConditionCacheBinding(model, adapter, device, {})

    img_dir = tmp_path / "images"
    img_dir.mkdir()
    Image.new("RGB", (64, 64), color=(120, 80, 40)).save(img_dir / "target.png")
    Image.new("RGB", (64, 64), color=(10, 20, 30)).save(img_dir / "ref_a.png")
    Image.new("RGB", (64, 64), color=(40, 50, 60)).save(img_dir / "ref_b.png")
    row = {"prompt": "combine two reference images", "image": "target.png", "edit_image": ["ref_a.png", "ref_b.png"]}
    prepared = adapter.prepare_sample(row, img_dir, model._condition_config)
    assert "sample_preprocess_ms" in prepared and prepared["sample_preprocess_ms"] >= 0.0

    step_snapshots = []
    for step in range(2):
        tracker.begin_step(step, device)
        tracker.begin_micro(0)
        cache.decide([cache.prepare(prepared)])
        loss = model(prepared)
        assert torch.isfinite(loss)
        cache.end_micro()
        tracker.end_micro()
        step_snapshots.append(tracker.end_step(step, data_wait_seconds=0.001, train_seconds=0.01))

    assert step_snapshots[0]["condition_encode_calls"] == 2
    assert step_snapshots[0]["condition_transfer_bytes"] > 0
    assert step_snapshots[1]["condition_encode_calls"] == 0
    assert step_snapshots[1]["condition_transfer_bytes"] == 0

    summary = tracker.stats()
    assert summary["steps"] == 2
    assert summary["encode_calls"] == {
        "ref_vision_encode": 1,
        "prefix_encode": 1,
        "gen_vision_encode": 2,
    }
    assert summary["condition_encode_calls"] == 2
    assert summary["encode_items"]["ref_vision_encode"] == 2
    assert summary["transfer_calls"] == {
        "ref_pixel_values": 2,
        "ref_grid_hw": 2,
        "prefix_input_ids": 1,
        "target_input_latents": 2,
    }
    assert summary["feature_bytes_max"]["ref_vision_embeds_bytes"] > 0
    assert summary["feature_bytes_max"]["past_key_values_bytes"] > 0
    assert summary["feature_bytes_max"]["indexes_image_bytes"] > 0
    for stage in (
        "sample_preprocess_ms",
        "ref_image_preprocess_ms",
        "ref_vision_encode_ms",
        "prefix_encode_ms",
        "target_image_preprocess_ms",
        "gen_vision_encode_ms",
        "dit_forward_ms",
    ):
        assert stage in summary["stage_timings_mean_ms"]

    cache.close()
    adapter.bind_tracker(model, None)
    assert pipe.tracker is None and pipe.dit.tracker is None


def _run_sft_steps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    enable_tracker: bool,
    enable_cache: bool,
) -> dict[str, object]:
    sft_module.seed_training(1234)
    config: dict[str, object] = {
        "data_root": str(tmp_path),
        "dataset_size": 2,
        "max_pixels": 65536,
        "fixed_pixels_tiers": None,
        "seed": 1234,
        "condition_stage_metrics": enable_tracker,
        "condition_cache_enabled": enable_cache,
    }

    class DummyAdapter:
        condition_skip_counters = ("skipped_prefix_encodes",)

        def bind_tracker(self, model: torch.nn.Module, tracker: object) -> None:
            model.tracker = tracker

        def condition_field_specs(self, model: torch.nn.Module) -> tuple[ConditionFieldSpec, ...]:
            del model
            return (ConditionFieldSpec("features", ("cond",), ("encoder",), ("prompt",), ("size",), 1),)

        def bind_condition_cache(self, model: torch.nn.Module, cache: object) -> None:
            model._condition_cache = cache

        def prepare_condition_request(
            self, model: torch.nn.Module, data: dict[str, object]
        ) -> dict[str, ConditionRequest]:
            del model
            return {
                "features": ConditionRequest(
                    {
                        "prompt": data["prompt"],
                        "weights": "v1",
                        "text": "t1",
                        "precision": "fp32",
                        "size": 32,
                    }
                )
            }

    class DummyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = torch.nn.Linear(2, 2).eval().requires_grad_(False)
            self.weight = torch.nn.Parameter(torch.tensor([1.25, -0.75], dtype=torch.float32))
            self.tracker = None
            self._condition_cache = None

        def forward(self, data: dict[str, object]) -> torch.Tensor:
            tracker = self.tracker
            cache = self._condition_cache
            x = data["tensor"]
            cached = cache.values.get("features") if cache is not None else None
            if cached is None:
                if tracker is not None:
                    with tracker.host_stage("ref_image_preprocess_ms"):
                        tracker.record_transfer("ref_pixel_values", x)
                    with tracker.gpu_stage("prefix_encode_ms"):
                        with torch.no_grad():
                            cond = self.encoder(x)
                    tracker.record_encode("prefix_encode", 1, {"past_key_values_bytes": cond.nbytes})
                else:
                    with torch.no_grad():
                        cond = self.encoder(x)
                if cache is not None:
                    cache.put("features", {"cond": cond})
            else:
                cond = cached["cond"]
                cache.counters["skipped_prefix_encodes"] += 1
            if tracker is not None:
                with tracker.gpu_stage("dit_forward_ms"):
                    noise = torch.randn_like(self.weight)
                    out = (self.weight * cond + noise * 0.1).square().mean()
            else:
                noise = torch.randn_like(self.weight)
                out = (self.weight * cond + noise * 0.1).square().mean()
            return out

    adapter = DummyAdapter()
    model = DummyModel()
    optimizer = torch.optim.AdamW([model.weight], lr=1e-2)
    sampler = ImageBatchSampler(2, 2, 1234)
    samples = [
        {"prompt": "p0", "tensor": torch.tensor([0.5, -1.5], dtype=torch.float32)},
        {"prompt": "p1", "tensor": torch.tensor([-0.25, 2.0], dtype=torch.float32)},
    ]

    trainer = sft_module.FSDPSFTTrainer.__new__(sft_module.FSDPSFTTrainer)
    trainer.world = 1
    trainer.rank = 0
    trainer.group = None
    trainer.control_group = None
    trainer.step = 0
    trainer.prefetch = None
    trainer.parameters = [model.weight]
    trainer.scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    trainer.profiler = SimpleNamespace(step=lambda _s: None)
    trainer.sampler = sampler
    trainer.dataset = samples
    trainer.args = Namespace(
        i2i_sft_config=config,
        global_batch_size=2,
        clip_grad=1.0,
        num_rollout=2,
        save=None,
        save_interval=0,
        seed=1234,
    )
    trainer.actor = SimpleNamespace(
        device=torch.device("cpu"),
        adapter=adapter,
        model=model,
        optimizer=optimizer,
        _trainable_mode="lora",
        _read_train_partition=lambda s: {"sample_id": torch.tensor(sampler.batch(s), dtype=torch.int64)},
        _rank0_then_agree=lambda work, what="": work(),
    )
    trainer.tracker = ConditionTracker(rank=0, world_size=1) if enable_tracker else None
    adapter.bind_tracker(model, trainer.tracker)
    trainer.condition_cache = ConditionCacheBinding(model, adapter, torch.device("cpu"), {}) if enable_cache else None

    reported: list[dict[str, object]] = []
    monkeypatch.setattr("relax.backends.fsdp.actor._collect_weight_sync_errors", lambda err: [err] if err else [])
    monkeypatch.setattr("relax.utils.distributed_utils.get_gloo_group", lambda: None)
    monkeypatch.setattr(torch.distributed, "broadcast_object_list", lambda *_a, **_kw: None)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        sft_module,
        "clip_sharded_gradients",
        lambda params, max_norm, _group: torch.nn.utils.clip_grad_norm_(params, max_norm),
    )
    monkeypatch.setattr(sft_module, "_report_sft_metrics", lambda _args, vals: reported.append(vals))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *_a, **_kw: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda *_a, **_kw: 0)

    trainer.train(0)
    trainer.train(1)

    return {
        "reported": reported,
        "losses": [r["train/loss"] for r in reported],
        "grad_norms": [r["train/grad_norm"] for r in reported],
        "weight": model.weight.detach().clone(),
        "rng_state": torch.get_rng_state().clone(),
        "trainer": trainer,
        "model": model,
    }


def test_trainer_parity_metrics_reporting_and_close_logging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    res_off = _run_sft_steps(tmp_path / "off", monkeypatch, enable_tracker=False, enable_cache=False)
    with caplog.at_level(logging.INFO):
        res_tracker_only = _run_sft_steps(
            tmp_path / "tracker_only", monkeypatch, enable_tracker=True, enable_cache=False
        )
        res_cache_only = _run_sft_steps(tmp_path / "cache_only", monkeypatch, enable_tracker=False, enable_cache=True)
        res_both = _run_sft_steps(tmp_path / "both", monkeypatch, enable_tracker=True, enable_cache=True)

    for candidate in (res_tracker_only, res_cache_only, res_both):
        assert res_off["losses"] == candidate["losses"]
        assert res_off["grad_norms"] == candidate["grad_norms"]
        assert torch.equal(res_off["weight"], candidate["weight"])
        assert torch.equal(res_off["rng_state"], candidate["rng_state"])

    assert res_tracker_only["trainer"].tracker is None
    assert res_tracker_only["model"].tracker is None
    assert res_cache_only["trainer"].condition_cache is None
    assert "perf/stage/train_ms" not in res_cache_only["reported"][0]
    assert res_cache_only["reported"][1]["condition_cache/effective_reuse_rate"] == pytest.approx(1.0)
    assert res_cache_only["reported"][1]["condition_cache/online_fallbacks"] == 0

    step0, step1 = res_both["reported"]
    assert step0["condition_cache/requests"] == 2
    assert step0["condition_cache/effective_reuses"] == 0
    assert step0["condition_cache/effective_reuse_rate"] == pytest.approx(0.0)
    assert step0["condition_cache/online_fallbacks"] == 2
    assert step0["condition_cache/entries"] == 2
    assert step0["condition_cache/charged_bytes"] > 0
    assert step1["condition_cache/requests"] == 2
    assert step1["condition_cache/effective_reuses"] == 2
    assert step1["condition_cache/effective_reuse_rate"] == pytest.approx(1.0)
    assert step1["condition_cache/local_hits"] == 2
    assert step1["condition_cache/local_hit_rate"] == pytest.approx(1.0)
    assert step1["condition_cache/online_fallbacks"] == 0
    assert step1["condition_cache/group_forced_online"] == 0
    assert step1["condition_cache/evictions"] == 0
    assert step1["condition_cache/peak_charged_bytes"] >= step0["condition_cache/charged_bytes"]

    assert step0["perf/condition_encode_calls"] == 2
    assert step0["perf/condition_transfer_bytes"] == 16
    assert step1["perf/condition_encode_calls"] == 0
    assert step1["perf/condition_transfer_bytes"] == 0
    assert step1["perf/step_peak_allocated_bytes"] == 0
    assert step1["perf/step_peak_reserved_bytes"] == 0
    assert step1["perf/cpu_peak_rss_bytes"] > 0
    for stage in (
        "perf/stage/dit_forward_ms",
        "perf/stage/backward_ms",
        "perf/stage/optimizer_ms",
        "perf/stage/train_ms",
    ):
        assert stage in step0 and stage in step1
    assert "perf/stage/prefix_encode_ms" in step0
    assert "perf/stage/prefix_encode_ms" not in step1

    assert res_both["trainer"].tracker is None
    assert res_both["trainer"].condition_cache is None
    assert res_both["model"].tracker is None
    assert res_both["model"]._condition_cache is None
    cache_log_count = caplog.text.count("i2i condition cache rank=0 stats=")
    assert cache_log_count == 2
    res_both["trainer"].close()
    assert caplog.text.count("i2i condition cache rank=0 stats=") == cache_log_count
    assert "i2i condition stage tracker rank=0 stats=" in caplog.text


def test_tracker_and_cache_cleanup_errors_do_not_mask_training_failure() -> None:
    trainer = sft_module.FSDPSFTTrainer.__new__(sft_module.FSDPSFTTrainer)
    trainer.prefetch = Mock()
    trainer.tracker = Mock()
    trainer.tracker.stats.side_effect = RuntimeError("tracker stats failure")
    cache_mock = Mock()
    cache_mock.stats.side_effect = RuntimeError("cache stats failure")
    cache_mock.close.side_effect = RuntimeError("cache close failure")
    trainer.condition_cache = cache_mock
    trainer.rank = 0
    original = RuntimeError("original training failure")
    trainer._train_step = Mock(side_effect=original)
    with pytest.raises(RuntimeError) as raised:
        trainer.train(0)
    assert raised.value is original
    assert trainer.tracker is None
    assert trainer.condition_cache is None
    trainer.prefetch.close.assert_called_once()
    cache_mock.close.assert_called_once()


def test_multi_rank_stage_and_cache_delta_aggregation(monkeypatch: pytest.MonkeyPatch) -> None:
    class StubCache:
        def __init__(self, snapshots: list[dict[str, int]]) -> None:
            self._snapshots = snapshots
            self._idx = 0
            self.specs = ()
            self.counters = {"control_ms": 0.0}

        def prepare(self, _data: object) -> list[tuple[int, int, int, int]]:
            return []

        def decide(self, _rows: object) -> None:
            pass

        def end_micro(self) -> None:
            pass

        def stats(self) -> dict[str, int]:
            val = self._snapshots[min(self._idx, len(self._snapshots) - 1)]
            self._idx += 1
            return val

        def close(self) -> None:
            pass

    class StubModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.float32))

        def forward(self, data: dict[str, object]) -> torch.Tensor:
            tracker = data["tracker"]
            tracker.add_host_time("sample_preprocess_ms", 4.0)
            tracker.record_transfer("ref_pixel_values", torch.ones((4,), dtype=torch.float32))
            tracker.record_encode("prefix_encode", 1)
            return (self.weight * 2.0).sum()

    model = StubModel()
    optimizer = torch.optim.SGD([model.weight], lr=0.01)
    sampler = ImageBatchSampler(2, 2, 7)
    tracker = ConditionTracker(rank=0, world_size=2)
    cache = StubCache(
        [
            {
                "lookups": 1,
                "local_hits": 0,
                "requests": 1,
                "effective_reuses": 0,
                "group_forced_online": 0,
                "evictions": 0,
                "entries": 1,
                "charged_bytes": 64,
                "peak_charged_bytes": 64,
            },
            {
                "lookups": 2,
                "local_hits": 1,
                "requests": 2,
                "effective_reuses": 1,
                "group_forced_online": 0,
                "evictions": 0,
                "entries": 1,
                "charged_bytes": 64,
                "peak_charged_bytes": 64,
            },
        ]
    )

    trainer = sft_module.FSDPSFTTrainer.__new__(sft_module.FSDPSFTTrainer)
    trainer.world = 2
    trainer.rank = 0
    trainer.group = "fsdp_group"
    trainer.control_group = "ctrl_group"
    trainer.step = 0
    trainer.prefetch = None
    trainer.parameters = [model.weight]
    trainer.scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    trainer.profiler = SimpleNamespace(step=lambda _s: None)
    trainer.sampler = sampler
    trainer.dataset = [{"tracker": tracker}, {"tracker": tracker}]
    trainer.tracker = tracker
    trainer.condition_cache = cache
    trainer._prev_cache_counters = (0, 0, 0, 0, 0, 0)
    trainer.args = Namespace(
        i2i_sft_config={"dataset_size": 2, "seed": 7},
        global_batch_size=2,
        clip_grad=1.0,
        num_rollout=2,
        save=None,
        save_interval=0,
        seed=7,
    )
    trainer.actor = SimpleNamespace(
        device=torch.device("cpu"),
        adapter=SimpleNamespace(bind_tracker=lambda *_a: None),
        model=model,
        optimizer=optimizer,
        _trainable_mode="lora",
        _read_train_partition=lambda s: {"sample_id": torch.tensor(sampler.batch(s), dtype=torch.int64)},
        _rank0_then_agree=lambda work, what="": work(),
    )

    import torch.distributed as dist

    def fake_all_reduce(tensor: torch.Tensor, op: object = dist.ReduceOp.SUM, group: object = None) -> None:
        del group
        if tensor.ndim == 0:
            tensor.mul_(2.0)
            return
        if op == dist.ReduceOp.SUM:
            tensor.mul_(2)
        elif op == dist.ReduceOp.MAX:
            if tensor.numel() == 3 and int(tensor[2].item()) >= 0:
                # 模拟 rank 1 拥有更高的 data_wait / peak
                other = torch.tensor([128, 256, 9_000_000], dtype=tensor.dtype)
                tensor.copy_(torch.maximum(tensor, other))

    def fake_all_gather(gathered: list[torch.Tensor], local: torch.Tensor, group: object = None) -> None:
        del group
        for idx in range(len(gathered)):
            gathered[idx].copy_(local)

    def fake_all_gather_object(
        gathered: list[dict[str, float]], local: dict[str, float], group: object = None
    ) -> None:
        del group
        gathered[0] = dict(local)
        gathered[1] = {"sample_preprocess_ms": 12.5, "rank1_only_stage_ms": 7.0, "train_ms": 50.0}

    reported: list[dict[str, object]] = []
    monkeypatch.setattr("relax.backends.fsdp.actor._collect_weight_sync_errors", lambda err: [err] if err else [])
    monkeypatch.setattr("relax.utils.distributed_utils.get_gloo_group", lambda: "gloo")
    monkeypatch.setattr(dist, "broadcast_object_list", lambda *_a, **_kw: None)
    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(dist, "all_gather", fake_all_gather)
    monkeypatch.setattr(dist, "all_gather_object", fake_all_gather_object)
    monkeypatch.setattr(
        sft_module,
        "clip_sharded_gradients",
        lambda params, max_norm, _group: torch.nn.utils.clip_grad_norm_(params, max_norm),
    )
    monkeypatch.setattr(sft_module, "_report_sft_metrics", lambda _args, vals: reported.append(vals))

    trainer.train(0)
    trainer.train(1)

    step0, step1 = reported
    assert step0["condition_cache/requests"] == 2
    assert step0["condition_cache/effective_reuses"] == 0
    assert step0["condition_cache/online_fallbacks"] == 2
    assert step1["condition_cache/requests"] == 2
    assert step1["condition_cache/effective_reuses"] == 2
    assert step1["condition_cache/effective_reuse_rate"] == pytest.approx(1.0)
    assert step1["condition_cache/online_fallbacks"] == 0
    assert step0["perf/condition_encode_calls"] == 2
    assert step0["perf/condition_transfer_bytes"] == 32
    assert step0["perf/stage/sample_preprocess_ms"] == pytest.approx(12.5)
    assert step0["perf/stage/rank1_only_stage_ms"] == pytest.approx(7.0)
    assert step0["perf/stage/data_wait_ms"] == pytest.approx(step0["perf/data_wait_seconds"] * 1000.0)
