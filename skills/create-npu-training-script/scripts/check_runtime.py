# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Check trusted dry-run arguments in the target Relax image, without starting
a training job."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import multiprocessing
import re
import sys
from pathlib import Path
from types import SimpleNamespace

from check_argv import check


def parse_training_args(argv: list[str]) -> argparse.Namespace:
    """Run the same parser as the training driver.

    Do not execute the supplied command.
    """
    if argv[:3] in (["python3", "-m", "relax.entrypoints.train"], ["python", "-m", "relax.entrypoints.train"]):
        argv = argv[3:]
    if not argv or not argv[0].startswith("--"):
        raise ValueError("expected training flags or python3 -m relax.entrypoints.train followed by flags")
    if "--help" in argv or "-h" in argv:
        raise ValueError("help is not a training configuration")
    original = sys.argv
    try:
        sys.argv = ["train.py", *argv]
        # The driver prints its entire namespace, which can include sensitive paths and values.
        with contextlib.redirect_stdout(io.StringIO()):
            from relax.utils.arguments import parse_args

            return parse_args()
    finally:
        sys.argv = original


def uses_qwen_gdn(args: argparse.Namespace) -> bool:
    if args.train_backend != "megatron" or args.megatron_to_hf_mode != "bridge" or not args.hf_checkpoint:
        return False
    path = Path(args.hf_checkpoint) / "config.json"
    if not path.is_file():
        print("GDN detection skipped: local HF config unavailable. Use --check-gdn for a known GDN model.")
        return False
    config = json.loads(path.read_text(encoding="utf-8"))
    text = config.get("text_config") or config
    model_type = text.get("model_type") or config.get("model_type") or ""
    return model_type.startswith(("qwen3_5", "qwen3_next")) and "linear_attention" in text.get("layer_types", [])


def check_fp32(args: argparse.Namespace) -> None:
    """A tiny CPU module tests the installed Float16Module without loading
    model weights."""
    import torch
    from megatron.core.transformer import module as mcore

    print(f"Megatron precision implementation: {mcore.__file__}")
    if not hasattr(mcore, "mark_keep_in_fp32"):
        raise ValueError("GDN requires mark_keep_in_fp32 in megatron.core.transformer.module. Use a compatible image.")
    config = SimpleNamespace(bf16=args.bf16, fp16=args.fp16, virtual_pipeline_model_parallel_size=None)
    if not (config.bf16 or config.fp16):
        print("FP32 marker available. Mixed precision wrapping not requested.")
        return
    model = torch.nn.Module()
    original = torch.tensor([1.000031, -0.123457], dtype=torch.float32, device="cpu")
    model.A_log = torch.nn.Parameter(original.clone())
    model.weight = torch.nn.Parameter(original.clone())
    marked = model.A_log
    mcore.mark_keep_in_fp32(marked)
    wrapped = mcore.Float16Module(config, model).module
    dtype = torch.bfloat16 if config.bf16 else torch.float16
    if wrapped.A_log is not marked or wrapped.A_log.dtype != torch.float32 or not torch.equal(wrapped.A_log, original):
        raise ValueError("Float16Module changed the identity, dtype or value of the marked FP32 parameter")
    if wrapped.weight.dtype != dtype:
        raise ValueError(f"Float16Module did not convert the unmarked parameter to {dtype}")
    print(f"FP32 preservation passed. Unmarked weights use {dtype}.")


def check_patch_file(patch: Path, name: str, source: Path) -> None:
    """Compare a runtime dependency with the postimage recorded in the
    requested Git patch."""
    header = f"diff --git a/{name} b/{name}\n"
    _, _, diff = patch.read_text(encoding="utf-8").partition(header)
    index = re.match(r"index [a-f0-9]+\.\.([a-f0-9]{7,40})\b", diff)
    if not index:
        raise ValueError(f"no Git postimage ID for {name} in {patch}")
    contents = source.read_bytes()
    blob = f"blob {len(contents)}\0".encode() + contents
    actual = hashlib.sha1(blob, usedforsecurity=False).hexdigest()
    if not actual.startswith(index[1]):
        raise ValueError(f"{source} has Git blob {actual}, expected {index[1]} from {patch}.")
    print(f"Matched {source} to patch blob {index[1]}.")


def check_weight_update_version(patch: Path) -> None:
    """Check both sides of the scheduler's paused weight update path without
    starting a service."""
    import sglang

    for module in ("weight_updater", "flush_wrapper"):
        path = f"srt/managers/scheduler_components/{module}.py"
        check_patch_file(patch, f"python/sglang/{path}", Path(sglang.__file__).parent / path)


def check_optimizer_shard() -> None:
    """Exercise MCore's native FP32 shard construction on one idle, allocated
    NPU."""
    import torch
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer, Range

    param = torch.nn.Parameter(torch.ones(4, device="npu", dtype=torch.float32))
    ranges = [{param.dtype: [{"param_map": {param: {"param": Range(1, 3)}}}]}]
    mapping = {param: (0, param.dtype, 0)}
    group = {"params": [param], "orig_group": {"params": [param]}}
    config = SimpleNamespace(use_precision_aware_optimizer_no_fp8_or_ds_fp8=False)
    DistributedOptimizer._build_model_and_main_param_groups(ranges, mapping, [group], config)
    (shard,) = group["orig_group"]["params"]
    if shard.numel() != 2 or shard.data_ptr() != param[1:].data_ptr():
        raise ValueError("unexpected FP32 shard layout; verify the installed MCore API")
    if not shard.is_leaf:
        raise ValueError("non-leaf FP32 optimizer shard. Check Megatron-LM fix #6982 before CPU offload.")
    print("FP32 optimizer shard is a leaf and shares storage with its model parameter.")


def check_gdn_prefill(args: argparse.Namespace) -> None:
    """Run a single 64-token chunk using the installed Ascend GDN backend."""
    import torch
    import torch_npu
    from sglang.srt.configs.mamba_utils import mamba2_state_dtype
    from sglang.srt.hardware_backend.npu.attention import ascend_gdn_backend

    if not torch_npu.npu.is_available():
        raise ValueError("GDN prefill needs an allocated, idle NPU")
    if args.sglang_device != "npu" or args.sglang_attention_backend != "ascend":
        raise ValueError("GDN prefill probe requires the Ascend SGLang backend")
    config = json.loads((Path(args.hf_checkpoint) / "config.json").read_text(encoding="utf-8"))
    text = config.get("text_config") or config
    dtype = args.sglang_dtype
    if dtype == "auto":
        dtype = text.get("dtype") or text.get("torch_dtype") or config.get("dtype") or config.get("torch_dtype")
    if dtype not in ("bfloat16", "bf16") or args.sglang_attn_dp_size != 1:
        raise ValueError("this GDN probe covers only BF16 attention with attention DP=1")
    tp = args.sglang_tp_size
    nk, nv = text["linear_num_key_heads"], text["linear_num_value_heads"]
    if nk % tp or nv % tp:
        raise ValueError("cannot infer per-rank GDN head counts without even TP sharding")
    nk, nv = nk // tp, nv // tp
    dk, dv = text["linear_key_head_dim"], text["linear_value_head_dim"]
    if args.sglang_mamba_ssm_dtype:
        state_dtype = getattr(torch, args.sglang_mamba_ssm_dtype)
    else:
        state_dtype = mamba2_state_dtype(SimpleNamespace(**text)).temporal
    print(f"Ascend GDN prefill: attention={dtype}, state={state_dtype}, TP={tp}, heads={nk}/{nv}", flush=True)
    lengths = torch.tensor([64], device="npu", dtype=torch.int32)
    offsets = torch.tensor([0, 64], device="npu", dtype=torch.int32)
    q = torch.ones(64, nk, dk, device="npu", dtype=torch.bfloat16)
    v = torch.ones(64, nv, dv, device="npu", dtype=torch.bfloat16)
    # With zero update and zero log decay, the entering state should survive unchanged.
    beta = torch.zeros(64, nv, device="npu", dtype=q.dtype)
    g = torch.zeros(64, nv, device="npu", dtype=torch.float32)
    state = torch.full((1, nv, dv, dk), 0.00123, device="npu", dtype=state_dtype)
    expected = state.clone()
    output, final, chunk = ascend_gdn_backend.AscendGDNAttnBackend.chunk_gdn(
        SimpleNamespace(actual_seq_lengths=lengths), q, q.clone(), v, g, beta, state, offsets
    )
    torch.testing.assert_close(chunk, expected, atol=0, rtol=0)
    torch.testing.assert_close(final, expected, atol=1e-8, rtol=1e-5)
    if output.shape != v.shape or not torch.isfinite(output).all().item():
        raise ValueError("invalid GDN prefill output")
    print("Ascend GDN prefill passed on one NPU.")


def run_gdn_probe(args: argparse.Namespace) -> None:
    # As in a rollout engine, import SGLang in a fresh process, outside MindSpeed's training patches.
    keys = (
        "hf_checkpoint",
        "sglang_device",
        "sglang_attention_backend",
        "sglang_dtype",
        "sglang_attn_dp_size",
        "sglang_tp_size",
        "sglang_mamba_ssm_dtype",
    )
    settings = argparse.Namespace(**{key: getattr(args, key) for key in keys})
    probe = multiprocessing.get_context("spawn").Process(target=check_gdn_prefill, args=(settings,))
    probe.start()
    try:
        probe.join(120)
        if probe.exitcode is None:
            raise RuntimeError("GDN prefill probe timed out")
        if probe.exitcode:
            raise RuntimeError(f"GDN prefill probe failed (exit {probe.exitcode}). See the worker exception above.")
    finally:
        if probe.is_alive():
            probe.kill()
            probe.join()
        probe.close()


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("total", type=int)
    cli.add_argument("--expect-backend", choices=["megatron", "fsdp_turbo"], required=True)
    cli.add_argument(
        "--check-gdn", action="store_true", help="require FP32 preservation even without a Qwen HF config"
    )
    cli.add_argument("--probe-optimizer", action="store_true", help="exercise FP32 sharding on an idle allocated NPU")
    cli.add_argument(
        "--optimizer-patch", type=Path, help="require the exact optimizer build from a Megatron Git patch"
    )
    cli.add_argument(
        "--probe-gdn-prefill", action="store_true", help="run Ascend GDN prefill on an idle allocated NPU"
    )
    cli.add_argument(
        "--sglang-patch", type=Path, help="require the distributed weight update implementation from this Git patch"
    )
    opts = cli.parse_args()
    try:
        argv = json.load(sys.stdin)["argv"]
        check(argv, opts.total, opts.expect_backend, check_sglang=True)
        args = parse_training_args(argv)
        if args.train_backend != opts.expect_backend:
            raise ValueError(f"resolved backend {args.train_backend} differs from {opts.expect_backend}")
        if "--use-checkpoint-opt-param-scheduler" in argv and not getattr(
            args, "use_checkpoint_opt_param_scheduler", False
        ):
            raise ValueError("the target parser did not enable the checkpoint optimizer schedule")
        print(f"Relax parser passed. Resolved backend: {args.train_backend}.")
        if args.train_backend != "megatron" and (opts.check_gdn or opts.probe_optimizer or opts.optimizer_patch):
            raise ValueError("the FP32 probes apply only to Megatron")
        if opts.optimizer_patch:
            from megatron.core.optimizer import distrib_optimizer

            check_patch_file(
                opts.optimizer_patch, "megatron/core/optimizer/distrib_optimizer.py", Path(distrib_optimizer.__file__)
            )
        if opts.sglang_patch:
            if args.loss_type == "sft":
                raise ValueError("--sglang-patch requires a rollout task")
            check_weight_update_version(opts.sglang_patch)
        gdn = opts.check_gdn or uses_qwen_gdn(args)
        if gdn:
            check_fp32(args)
        if opts.probe_optimizer:
            if not (args.use_distributed_optimizer and args.optimizer_cpu_offload):
                raise ValueError("--probe-optimizer needs a distributed optimizer with CPU offload")
            check_optimizer_shard()
        elif args.train_backend == "megatron" and args.use_distributed_optimizer and args.optimizer_cpu_offload:
            print("FP32 optimizer sharding unverified. Use --probe-optimizer on an idle NPU when applicable.")
        if opts.probe_gdn_prefill:
            if not gdn or args.loss_type == "sft":
                raise ValueError("--probe-gdn-prefill requires a GDN model and local SGLang rollout")
            run_gdn_probe(args)
        print("Image checks complete. Model loading, training, rollout and peak memory still require a run.")
    except (
        OSError,
        ImportError,
        KeyError,
        AttributeError,
        TypeError,
        ValueError,
        AssertionError,
        RuntimeError,
    ) as exc:
        cli.error(f"{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
