"""Collect the SGLang memory lifecycle suite in the 910C NPU job.

The implementation stays shared with the CPU suite so lifecycle ordering is
checked in both environments without duplicating test logic.
"""

__all__ = (
    "lifecycle",
    "npu_comm_backend",
    "resume_lifecycle",
    "test_backend_resume_failure_returns_on_both_ranks",
    "test_partial_comm_release_retry_runs_backend_again",
    "test_production_manager_kv_retry_agrees_on_both_ranks",
    "test_qwen38_failed_flush_does_not_publish_offload_state_or_unmap",
    "test_qwen38_flush_skips_unmapped_kv_pools",
    "test_qwen38_live_flush_clears_pools_and_busy_flush_preserves_them",
    "test_qwen38_pause_failure_stops_release_and_preserves_completed_tags",
    "test_qwen38_release_flushes_before_marking_and_unmapping_kv",
    "test_qwen38_restore_failure_blocks_collective_rebuild",
    "test_qwen38_resume_retry_rebuilds_communication_domains",
    "test_qwen38_weights_only_release_does_not_touch_kv_pools",
    "test_qwen38_busy_rank_prevents_release",
    "test_weights_failure_returns_on_both_real_gloo_ranks",
)
from tests.cpu.backends.sglang.test_qwen38_memory_lifecycle import (
    lifecycle,
    npu_comm_backend,
    resume_lifecycle,
    test_backend_resume_failure_returns_on_both_ranks,
    test_partial_comm_release_retry_runs_backend_again,
    test_production_manager_kv_retry_agrees_on_both_ranks,
    test_qwen38_busy_rank_prevents_release,
    test_qwen38_failed_flush_does_not_publish_offload_state_or_unmap,
    test_qwen38_flush_skips_unmapped_kv_pools,
    test_qwen38_live_flush_clears_pools_and_busy_flush_preserves_them,
    test_qwen38_pause_failure_stops_release_and_preserves_completed_tags,
    test_qwen38_release_flushes_before_marking_and_unmapping_kv,
    test_qwen38_restore_failure_blocks_collective_rebuild,
    test_qwen38_resume_retry_rebuilds_communication_domains,
    test_qwen38_weights_only_release_does_not_touch_kv_pools,
    test_weights_failure_returns_on_both_real_gloo_ranks,
)
