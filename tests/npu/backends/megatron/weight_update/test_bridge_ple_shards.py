# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from collections.abc import Iterator
from multiprocessing import TimeoutError, get_context
from types import SimpleNamespace

import pytest

from tests.cpu.backends.megatron.weight_update.test_bridge_ple_shards import (
    PLECaseRunner,
    PLECheck,
    _make_ple_converter,
    test_bridge_ple_shard_count_matches_mapping_and_rejects_non_ple,
    test_bridge_ple_shards_exports_on_owner_and_non_owner_pp_ranks,
    test_bridge_ple_shards_restores_pp_group_on_early_close,
)


__all__ = (
    "test_bridge_ple_shard_count_matches_mapping_and_rejects_non_ple",
    "test_bridge_ple_shards_exports_on_owner_and_non_owner_pp_ranks",
    "test_bridge_ple_shards_restores_pp_group_on_early_close",
)


@pytest.fixture(scope="module")
def run_ple_case() -> Iterator[PLECaseRunner]:
    # MindSpeed installs transfer_to_npu process-wide. Import it once outside the pytest worker.
    with get_context("spawn").Pool(1) as worker:

        def run(check: PLECheck, owner: bool, row_rank: int) -> None:
            result = worker.apply_async(_run_mindspeed_case, (check, owner, row_rank))
            try:
                result.get(timeout=180)
            except TimeoutError:
                worker.terminate()
                pytest.fail("MindSpeed PLE worker timed out after 180 seconds")

        yield run
        worker.close()
        worker.join()


def _run_mindspeed_case(check: PLECheck, owner: bool, row_rank: int) -> None:
    from mindspeed_bridge.models.qwen4_exp.qwen4_exp_bridge import PLENGramEmbeddingMapping

    # Keep TP distinct from EP so selecting the wrong collective cannot pass.
    ep_group = SimpleNamespace(size=lambda: 4, rank=lambda: row_rank)
    tp_group = SimpleNamespace(size=lambda: 2, rank=lambda: row_rank % 2)
    with pytest.MonkeyPatch.context() as monkeypatch:
        converter = _make_ple_converter(monkeypatch, PLENGramEmbeddingMapping, owner, tp_group, ep_group)
        try:
            check(converter, monkeypatch)
        except pytest.fail.Exception as exc:
            # pytest.raises failures derive from BaseException and cannot cross a process pool.
            raise AssertionError(str(exc)) from exc
