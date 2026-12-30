# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""GDN direct exchange and selective recomputation with TP2 and CP2."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.multiprocessing as mp

from tests.gpux2.backends.megatron.test_gdn_cp_gpu import (
    _assert_grad_close,
    _build_gdn,
    _forward_backward,
    _use_one_fla_config,
)


def _worker_gdn_direct(rank: int, init_method: str, control_dir: str, artifact_id: str) -> None:
    import importlib.util
    from datetime import timedelta
    from unittest.mock import patch

    import torch.distributed as dist

    torch.cuda.set_device(rank)
    _use_one_fla_config()  # Megatron imports FLA and creates its autotuners.
    from megatron.core import parallel_state
    from megatron.core.packed_seq_params import PackedSeqParams

    from relax.hot_tune.megatron.operators.gdn import gdn_cp_patch
    from relax.hot_tune.megatron.operators.recompute import MegatronRecompute

    dist.init_process_group("nccl", init_method=init_method, rank=rank, world_size=4, timeout=timedelta(seconds=120))
    parallel_state.initialize_model_parallel(
        tensor_model_parallel_size=2, context_parallel_size=2, distributed_timeout_minutes=2
    )
    try:
        source = Path(__file__).resolve().parents[4] / (
            "examples/hot_tune/sft-operator-updates/runtime_artifacts/gdn_cp_direct.py"
        )
        spec = importlib.util.spec_from_file_location("gdn_cp_direct", source)
        artifact = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(artifact)
        gdn = _build_gdn("chunkwise", sequence_parallel=True)
        cp_group = parallel_state.get_context_parallel_group()
        lengths = (512, 512)
        offsets = [0, lengths[0], sum(lengths)]
        cu = torch.tensor(offsets, device="cuda", dtype=torch.int32)

        def packed():
            metadata = PackedSeqParams(
                qkv_format="thd",
                cu_seqlens_q=cu,
                cu_seqlens_kv=cu,
                cu_seqlens_q_padded=cu,
                cu_seqlens_kv_padded=cu,
                max_seqlen_q=max(lengths),
                max_seqlen_kv=max(lengths),
                cp_partition_mode="zigzag",
                cp_group=cp_group,
                local_cp_size=2,
            )
            metadata.cu_seqlens_q_cpu = offsets
            return metadata

        generator = torch.Generator(device="cuda").manual_seed(51 + rank)
        shape = (offsets[-1] // 4, 1, gdn.config.hidden_size)
        hidden = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)
        grad_out = torch.randn(shape, device="cuda", generator=generator)
        expected = _forward_backward(gdn, hidden, packed(), grad_out)

        def assert_parity(actual):
            for got, want in zip(actual[:2], expected[:2], strict=True):
                torch.testing.assert_close(got, want, rtol=0, atol=0)
            for name, grad in actual[2].items():
                _assert_grad_close(grad, expected[2][name], name)

        native = gdn.forward
        with patch.object(gdn, "forward", lambda *args, **kw: artifact.gdn_forward(native, gdn, args, kw)):
            assert_parity(_forward_backward(gdn, hidden, packed(), grad_out))
        assert artifact._route.cache_info().misses == 1

        native_compute = gdn._forward_compute
        recompute = MegatronRecompute([gdn])
        candidate = {"gdn": True}
        recompute.plan(candidate)
        update = recompute.prepare(candidate)
        update.commit()
        try:
            assert_parity(_forward_backward(gdn, hidden, packed(), grad_out))
            witness = update.witness()
            assert witness["executed"]
            assert gdn._forward_compute == native_compute
            assert witness["checkpoint_forwards"] == witness["grad_enabled_calls"] == 1
        finally:
            update.rollback()
        assert_parity(_forward_backward(gdn, hidden, packed(), grad_out))

        directory = Path(control_dir)
        args = SimpleNamespace(context_parallel_size=cp_group.size())
        target = gdn_cp_patch(args, directory / "artifacts", directory, [gdn])
        update = target.prepare({"artifact_id": artifact_id})
        update.commit()
        try:
            assert_parity(_forward_backward(gdn, hidden, packed(), grad_out))
            assert update.witness()["executed"]
        finally:
            update.rollback()
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="requires four GPUs for TP2 and CP2")
def test_gdn_direct_exchange_and_selective_recompute(tmp_path, monkeypatch):
    """Compare both runtime changes to the same native GDN on the same packed
    input."""
    # The bare workers use overlapping TP, CP and TP×CP NCCL communicators.
    monkeypatch.setenv("NCCL_LAUNCH_ORDER_IMPLICIT", "1")
    import hashlib

    from relax.hot_tune.sft.service import SFTControl
    from relax.hot_tune.state import publish_json

    source = (
        Path(__file__).resolve().parents[4]
        / "examples/hot_tune/sft-operator-updates/runtime_artifacts/gdn_cp_direct.py"
    ).read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    inbox = tmp_path / "artifacts"
    inbox.mkdir()
    (inbox / f"{digest}.py").write_bytes(source)
    site = "megatron.gdn_cp"
    abi = "gdn-cp-forward-v1"
    publish_json(tmp_path / "call-sites.json", {site: {"abi": abi}})
    artifact = SFTControl(tmp_path, mode="benchmark", inbox=inbox).register_artifact(
        {"call_site": site, "abi": abi, "sha256": digest}
    )
    mp.spawn(
        _worker_gdn_direct,
        args=((tmp_path / "rendezvous").as_uri(), str(tmp_path), artifact["id"]),
        nprocs=4,
        join=True,
    )
