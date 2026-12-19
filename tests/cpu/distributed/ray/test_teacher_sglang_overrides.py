# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import sys
from types import ModuleType, SimpleNamespace

from relax.utils.opd.opd_utils import (
    build_teacher_engine_args,
    build_teacher_overrides,
    teacher_sglang_parse_args,
)


def test_teacher_checkpoint_and_mem_fraction_are_projected_to_engine_args():
    args = SimpleNamespace(
        hf_checkpoint="/student",
        opd_teacher_delta_dir=None,
        opd_teacher_routes=None,
        opd_teacher_key=None,
        teacher_hf_checkpoint="/teacher",
        teacher_sglang_mem_fraction_static=0.73,
        sglang_mem_fraction_static=0.42,
    )

    overrides = build_teacher_overrides(args, colocate_sync=True)
    engine_args = build_teacher_engine_args(args, overrides)

    assert overrides["model_path"] == "/teacher"
    assert overrides["load_format"] == "auto"
    assert overrides["enable_memory_saver"] is True
    assert overrides["mem_fraction_static"] == 0.73
    assert engine_args is not args
    assert engine_args.hf_checkpoint == "/teacher"
    assert args.hf_checkpoint == "/student"
    assert engine_args.sglang_mem_fraction_static == 0.73
    assert args.sglang_mem_fraction_static == 0.42


def test_policy_replay_capture_is_excluded_from_managed_teacher():
    flags = dict(
        use_rollout_routing_replay=True,
        use_rollout_indexer_replay=True,
        use_rollout_mm_embedding_replay=True,
        record_memory_history=True,
    )
    policy = SimpleNamespace(**flags)
    teacher = build_teacher_engine_args(policy, {})

    assert all(getattr(policy, flag) for flag in flags)
    assert all(not getattr(teacher, flag) for flag in flags)


def test_teacher_sglang_parse_args_only_keeps_explicit_overrides(monkeypatch):
    server_args = ModuleType("sglang.srt.server_args")

    class _ServerArgs:
        @staticmethod
        def add_cli_args(parser):
            parser.add_argument("--model-path", default="/default-model")
            parser.add_argument("--mem-fraction-static", type=float, default=0.5)

    server_args.ServerArgs = _ServerArgs
    monkeypatch.setitem(sys.modules, "sglang", ModuleType("sglang"))
    monkeypatch.setitem(sys.modules, "sglang.srt", ModuleType("sglang.srt"))
    monkeypatch.setitem(sys.modules, "sglang.srt.server_args", server_args)
    monkeypatch.setattr(
        sys,
        "argv",
        ["prog", "--teacher-sglang-mem-fraction-static", "0.73"],
    )

    args = teacher_sglang_parse_args()

    assert args.teacher_sglang_mem_fraction_static == 0.73
    assert not hasattr(args, "teacher_sglang_model_path")
