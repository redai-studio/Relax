# Copyright (c) 2026 Relax Authors. All Rights Reserved.


import pytest
import torch
import torch.nn.functional as F

from relax.backends.megatron import model as training
from tests.cpu.backends.megatron.test_score_centering_loss import _args, _backend


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("cp_size,cp_rank", [(1, 0), (2, 0), (2, 1)])
@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_response_only_cast_matches_full_cast_loss_and_gradients(monkeypatch, dtype, cp_size, cp_rank, temperature):
    backend, _ = _backend(monkeypatch, rank=cp_rank, cp_size=cp_size)
    calculate = backend.calculate_log_probs_and_entropy

    def token_metrics(logits, tokens, *args, **kwargs):
        assert logits.dtype == torch.float32
        return calculate(logits, tokens, *args, **kwargs)

    monkeypatch.setattr(backend, "calculate_log_probs_and_entropy", token_metrics)
    args = _args(
        advantage_estimator="grpo",
        rollout_temperature=temperature,
        bf16=dtype == torch.bfloat16,
        fp16=dtype == torch.float16,
        use_opd=False,
    )
    # The first response uses both local chunks on CP rank 0. The second
    # response is wholly on CP rank 1 (its predictor rows are 6 through 9).
    lengths = [16, 11]
    padded = [16, 16] if cp_size > 1 else None
    kwargs = dict(
        args=args,
        total_lengths=lengths,
        response_lengths=[13, 4],
        padded_total_lengths=padded,
        unconcat_tokens=[torch.arange(length) % 19 for length in lengths],
        with_entropy=True,
    )
    logits = torch.randn(1, sum(padded or lengths) // cp_size, 19, generator=torch.Generator().manual_seed(17))
    logits = logits.to(dtype).requires_grad_()
    legacy_logits = logits.detach().clone().requires_grad_()
    _, actual = backend.get_log_probs_and_entropy(logits, **kwargs)
    _, expected = backend.get_log_probs_and_entropy(legacy_logits.float(), **kwargs)

    if cp_size == 2 and cp_rank == 0:
        assert actual["log_probs"][1].numel() == 0
    for key in ("log_probs", "entropy"):
        for current, prior in zip(actual[key], expected[key], strict=True):
            torch.testing.assert_close(current, prior, atol=0, rtol=0)

    def objective(metrics):
        return sum(t.sum() for t in metrics["log_probs"]) - 0.2 * sum(t.sum() for t in metrics["entropy"])

    objective(actual).backward()
    objective(expected).backward()
    torch.testing.assert_close(logits.grad, legacy_logits.grad, atol=0, rtol=0)
    assert torch.count_nonzero(logits.grad)


@pytest.mark.parametrize(
    "overrides",
    [
        {"advantage_estimator": "score_centering"},
        {"loss_type": "sft"},
        {"loss_type": "value_loss"},
        {"loss_type": "custom_loss"},
        {"task_type": "seq_cls"},
        {"task_type": "embedding"},
        {"use_opd": True},
        {"mtp_only_training": True},
        {"bf16": False},
    ],
)
def test_response_only_cast_scope(monkeypatch, overrides):
    backend, _ = _backend(monkeypatch)
    opts = {"advantage_estimator": "grpo", "bf16": True}
    assert backend.use_response_only_fp32_logits(_args(**opts))
    assert not backend.use_response_only_fp32_logits(_args(**(opts | overrides)))


@pytest.mark.parametrize("cp_size,cp_rank", [(1, 0), (2, 0), (2, 1)])
@pytest.mark.parametrize("empty_shard", [False, True])
@pytest.mark.parametrize("entropy_coef", [0.0, 0.1])
def test_chunked_grpo_main_head_loss_and_gradients(monkeypatch, cp_size, cp_rank, empty_shard, entropy_coef):
    backend, _ = _backend(monkeypatch, rank=cp_rank, cp_size=cp_size)
    monkeypatch.setenv("RELAX_SFT_FUSED_LINEAR_CE", "1")
    args = _args(
        advantage_estimator="grpo",
        bf16=True,
        use_opd=False,
        opd_token_selection=None,
        eps_clip=0.2,
        eps_clip_high=0.2,
        log_probs_chunk_size=3,
        entropy_coef=entropy_coef,
        overlap_grad_reduce=True,
        recompute_loss_function=False,
    )
    lengths = [11, 11] if empty_shard else [16, 11]
    response_lengths = [0, 0] if empty_shard else [13, 4]
    if empty_shard and (cp_size, cp_rank) == (2, 0):
        response_lengths = [4, 4]  # Score on the other CP rank while this one has no response rows.
    padded = [16, 16] if cp_size > 1 else None
    kwargs = dict(
        args=args,
        total_lengths=lengths,
        response_lengths=response_lengths,
        padded_total_lengths=padded,
        unconcat_tokens=[torch.arange(length) % 19 for length in lengths],
    )
    torch.manual_seed(25)
    hidden = torch.randn(1, sum(padded or lengths) // cp_size, 8).bfloat16().requires_grad_()
    reference_hidden = hidden.detach().clone().requires_grad_()
    # Model-precision logits with FP32 accumulation for the head gradient.
    weight = torch.randn(19, 8).bfloat16().float().requires_grad_()
    reference_weight = weight.detach().clone().requires_grad_()
    reference = F.linear(reference_hidden.float(), reference_weight).bfloat16()
    call_sizes = []

    def head(states):
        call_sizes.append(states.size(0))
        return F.linear(states.float(), weight).bfloat16(), None

    head._relax_chunked_grad_overlap_safe = True

    def unexpected_fused_ce(*_):
        raise AssertionError("GRPO must retain its existing scoring backend")

    head._relax_fused_linear_ce = unexpected_fused_ce
    with torch.no_grad():
        for with_entropy in (False, True):
            call_sizes.clear()
            _, expected = backend.get_log_probs_and_entropy(reference, **kwargs, with_entropy=with_entropy)
            _, actual = backend.get_log_probs_and_entropy(
                hidden, **kwargs, with_entropy=with_entropy, lm_head_forward=head
            )
            for key in expected:
                for got, want in zip(actual[key], expected[key], strict=True):
                    torch.testing.assert_close(got, want, rtol=0, atol=0)
    assert sum(call_sizes) == sum(lp.numel() for lp in expected["log_probs"])
    call_sizes.clear()
    token_count = sum(lp.numel() for lp in expected["log_probs"])
    loss_masks = [(torch.arange(length) % 3 != 1).float() for length in response_lengths]
    batch = {
        "total_lengths": lengths,
        "response_lengths": response_lengths,
        "padded_total_lengths": padded,
        "unconcat_tokens": kwargs["unconcat_tokens"],
        "log_probs": [lp + 0.05 for lp in expected["log_probs"]],
        "advantages": torch.linspace(-0.9, 1.1, token_count),
        "loss_masks": loss_masks,
    }
    reducer = backend.get_sum_of_sample_mean(lengths, response_lengths, loss_masks, padded_total_lengths=padded)
    want_loss, want_metrics = backend._compute_loss_and_metrics(
        args, batch, reference, reducer, is_embedding=False, lm_head_forward=None
    )
    got_loss, got_metrics = backend._compute_loss_and_metrics(
        args, batch, hidden, reducer, is_embedding=False, lm_head_forward=head
    )
    torch.testing.assert_close(got_loss, want_loss, rtol=0, atol=0)
    torch.testing.assert_close(got_metrics, want_metrics, rtol=0, atol=0)
    assert max(call_sizes) <= args.log_probs_chunk_size
    assert sum(call_sizes) == max(1, token_count)
    got_loss.backward()
    want_loss.backward()
    torch.testing.assert_close(hidden.grad, reference_hidden.grad, rtol=0, atol=0)
    torch.testing.assert_close(weight.grad, reference_weight.grad, rtol=2e-5, atol=1e-6)
    assert sum(call_sizes) == 2 * max(1, token_count)


def test_chunked_grpo_main_bypass_preserves_detached_mtp_calls(monkeypatch):
    args = _args(
        advantage_estimator="grpo",
        bf16=True,
        use_opd=False,
        enable_mtp_training=True,
        mtp_detach_paths=("lm-head",),
        untie_embeddings_and_output_weights=True,
    )
    monkeypatch.delenv("RELAX_RL_SELECTIVE_LOGITS", raising=False)
    assert not training._resolve_rl_selective_logits(args, "actor")
    monkeypatch.setenv("RELAX_RL_SELECTIVE_LOGITS", "1")
    assert training._resolve_rl_selective_logits(args, "actor")
    with pytest.raises(ValueError, match="detach"):
        training._resolve_rl_selective_logits(_args(**(vars(args) | {"mtp_detach_paths": ()})), "actor")

    class Head(torch.nn.Linear):
        sequence_parallel = False
        tp_group = object()

        def forward(self, hidden, weight=None, runtime_gather_output=None):
            return F.linear(hidden, self.weight if weight is None else weight), None

    head = Head(4, 7, bias=False)
    model = torch.nn.Module()
    model.output_layer = head
    hidden = torch.randn(5, 1, 4, requires_grad=True)
    with training._bypass_output_layer(model, grpo_response_head=True) as project:
        for start in (0, 1, 3):
            mtp_logits, _ = head(hidden[start:], weight=head.weight.detach())
            assert mtp_logits.shape == (5 - start, 1, 7)
        passthrough, _ = head(hidden)
        assert passthrough is hidden
    main_logits, _ = project(hidden[:2])
    torch.testing.assert_close(main_logits, head(hidden[:2])[0], rtol=0, atol=0)


@pytest.mark.parametrize("last_pp_rank", [False, True])
def test_grpo_non_output_chunk_keeps_hidden_states(monkeypatch, last_pp_rank):
    monkeypatch.setattr(training.mpu, "is_pipeline_last_stage", lambda: last_pp_rank)
    stage = torch.nn.Module()
    stage.post_process = False  # An earlier VPP chunk can live on the last physical rank.
    stage.output_layer = torch.nn.Identity()
    hidden = torch.randn(4, 1, 8, requires_grad=True)
    with training._bypass_output_layer(stage, grpo_response_head=True) as project:
        assert project is None
        assert stage.output_layer(hidden) is hidden


def test_supports_fp32_output_inspects_wrapper_stack_and_language_model():
    class StrictModel(torch.nn.Module):
        def forward(self, input_ids, position_ids=None, attention_mask=None, labels=None, packed_seq_params=None):
            return input_ids

    class Float16Wrapper(torch.nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, *inputs, fp32_output=True, **kwargs):
            return self.module(*inputs, **kwargs)

    class PassThroughWrapper(torch.nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, *inputs, **kwargs):
            return self.module(*inputs, **kwargs)

    class VLWrapper(torch.nn.Module):
        def __init__(self, language_model):
            super().__init__()
            self.language_model = language_model

        def forward(self, input_ids, **kwargs):
            return self.language_model(input_ids=input_ids, **kwargs)

    class ExplicitFp32OutputModel(torch.nn.Module):
        def forward(self, input_ids, *, fp32_output=True):
            return input_ids

    assert not training._supports_fp32_output(StrictModel())
    assert training._supports_fp32_output(PassThroughWrapper(Float16Wrapper(StrictModel())))
    assert not training._supports_fp32_output(PassThroughWrapper(StrictModel()))
    assert not training._supports_fp32_output(VLWrapper(StrictModel()))
    assert training._supports_fp32_output(VLWrapper(ExplicitFp32OutputModel()))
    assert training._supports_fp32_output(ExplicitFp32OutputModel())


def test_forward_only_skips_fp32_output_for_models_without_parameter(monkeypatch):
    from types import SimpleNamespace

    args = _args(
        advantage_estimator="grpo",
        bf16=True,
        fp16=False,
        use_opd=False,
        allgather_cp=False,
        custom_megatron_before_log_prob_hook_path=None,
        data_pad_size_multiplier=1,
        empty_unused_memory_level=0,
        micro_batch_size=1,
        qkv_format="thd",
        seq_length=4,
        use_dynamic_batch_size=False,
        use_rollout_entropy=False,
        rl_selective_logits=False,
    )
    batch = dict(
        unconcat_tokens=[torch.tensor([0, 1, 2])],
        tokens=torch.tensor([[0, 1, 2]]),
        packed_seq_params=None,
        total_lengths=[3],
        response_lengths=[2],
        full_loss_masks=None,
    )

    class StrictModel(torch.nn.Module):
        def forward(self, input_ids, position_ids, attention_mask, labels, packed_seq_params, loss_mask):
            return torch.ones((1, input_ids.shape[1], 5), dtype=torch.float32)

    class VLStrictModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = StrictModel()

        def forward(self, **kwargs):
            return self.language_model(**kwargs)

    class Float16StrictModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.module = StrictModel()
            self.seen_fp32_output = []

        def forward(self, *inputs, fp32_output=True, **kwargs):
            self.seen_fp32_output.append(fp32_output)
            out = self.module(*inputs, **kwargs)
            return out if fp32_output else out.bfloat16()

    class Iterator:
        micro_batch_indices = [[0]]

        def reset(self):
            pass

    seen_dtypes = []

    def score(logits, **_kwargs):
        seen_dtypes.append(logits.dtype)
        return torch.empty(0), {"ok": [torch.ones(1)]}

    monkeypatch.setattr(training, "get_batch", lambda *a, **kw: batch)
    monkeypatch.setattr(training, "get_model_config", lambda m: SimpleNamespace(timers=None, fp8=None))
    monkeypatch.setattr(training.mpu, "is_pipeline_last_stage", lambda: True)

    for model, replay, prefix, expected_dtype in [
        (StrictModel(), False, "", torch.float32),
        (VLStrictModel(), False, "", torch.float32),
        (Float16StrictModel(), False, "", torch.bfloat16),
        (Float16StrictModel(), True, "", torch.float32),
        (Float16StrictModel(), True, "ref_", torch.bfloat16),
    ]:
        args.use_rollout_sampling_replay = replay
        iterator = Iterator()

        def cpu_schedule(**kwargs):
            output, callback = kwargs["forward_step_func"](iterator, model)
            _, result = callback(output)
            return [result]

        monkeypatch.setattr(training, "get_forward_backward_func", lambda: cpu_schedule)
        seen_dtypes.clear()
        training.forward_only(
            score, args, [model], [iterator], [1], store_prefix=prefix, per_sample_output=False, policy_log_probs=True
        )
        assert seen_dtypes == [expected_dtype]
        if isinstance(model, Float16StrictModel):
            assert model.seen_fp32_output == [expected_dtype == torch.float32]


def test_chunked_mtp_lora_sp_guard_covers_grpo_only_opt_in(monkeypatch):
    from types import SimpleNamespace

    head = torch.nn.Module()
    head.to_wrap = SimpleNamespace(sequence_parallel=True)
    chunk = torch.nn.Module()
    chunk.output_layer = head
    config = SimpleNamespace(
        mtp_loss_type="ce",
        mtp_loss_early_backward=False,
        cross_entropy_loss_fusion=False,
        cross_entropy_fusion_impl="native",
    )
    monkeypatch.setattr(training, "get_model_config", lambda _m: config)

    args = _args(
        advantage_estimator="grpo",
        enable_mtp_training=True,
        sft_chunked_logits=False,
        mtp_detach_paths=["lm-head"],
        use_opd=False,
        mtp_only_training=False,
        cross_entropy_loss_fusion=False,
        rl_selective_logits=False,
        recompute_loss_function=False,
    )
    monkeypatch.delenv("RELAX_RL_SELECTIVE_LOGITS", raising=False)
    monkeypatch.delenv("RELAX_GRPO_CHUNKED_MTP_LOSS", raising=False)
    training.synchronize_model_setup(args, training._chunked_head_error(args, [chunk]))

    monkeypatch.setenv("RELAX_GRPO_CHUNKED_MTP_LOSS", "1")
    with pytest.raises(ValueError, match="without LoRA"):
        training.synchronize_model_setup(args, training._chunked_head_error(args, [chunk]))

    config.mtp_loss_type = "e2e_tv"
    training.synchronize_model_setup(args, training._chunked_head_error(args, [chunk]))


@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_masked_grpo_matches_dense_policy_loss_and_gradients(monkeypatch, temperature):
    backend, _ = _backend(monkeypatch)
    args = _args(
        advantage_estimator="grpo",
        bf16=True,
        use_opd=False,
        opd_token_selection=None,
        rollout_temperature=temperature,
        context_parallel_size=1,
        use_rollout_sampling_replay=False,
        use_rollout_entropy=False,
        custom_tis_function_path=None,
        calculate_per_token_loss=True,
        eps_clip=0.2,
        eps_clip_high=0.2,
        eps_clip_c=3.0,
        kl_coef=0.0,
        use_kl_loss=True,
        kl_loss_coef=0.03,
        kl_loss_type="low_var_kl",
        use_unbiased_kl=False,
        use_tis=True,
        tis_clip=2.0,
        tis_clip_low=0.0,
    )
    masks = [torch.tensor([1, 0, 0, 1, 0, 1]), torch.ones(2), torch.zeros(3)]
    lengths = [9, 6, 5]
    responses = [mask.numel() for mask in masks]
    batch = {
        "total_lengths": lengths,
        "response_lengths": responses,
        "unconcat_tokens": [torch.arange(n) % 11 for n in lengths],
        "loss_masks": masks,
        "advantages": torch.linspace(-0.9, 1.1, sum(responses)),
    }
    reducer = backend.get_sum_of_sample_mean(lengths, responses, masks, True)
    logits = torch.randn(1, sum(lengths), 11, generator=torch.Generator().manual_seed(32)).bfloat16()
    with torch.no_grad():
        _, scores = backend.get_log_probs_and_entropy(logits.float(), args=args, with_entropy=False, **batch)
    batch["rollout_log_probs"] = scores["log_probs"]
    batch["log_probs"] = [x + 0.05 for x in scores["log_probs"]]
    batch["ref_log_probs"] = [x - 0.1 for x in scores["log_probs"]]
    dense = logits.clone().requires_grad_()
    expected_loss, expected_metrics = backend.policy_loss_function(args, batch, dense, reducer)
    expected_loss.backward()

    # A hybrid step may merge a partially masked mini with a fully dense or empty mini.
    fields = ("loss_masks", "response_lengths", "total_lengths")
    left = {key: batch[key][:2] for key in fields}
    right = {key: batch[key][2:] for key in fields}
    for mini in (left, right):
        backend.prepare_response_indices(args, mini, device=logits.device)
    batch["response_indices"] = left["response_indices"] + right["response_indices"]
    indices, full, empty = batch["response_indices"]
    assert indices.tolist() == [0, 3, 5] and empty is None and full is None
    assert indices.untyped_storage().nbytes() == indices.nbytes
    for key in ("log_probs", "ref_log_probs"):
        batch[key][0] = batch[key][0] * masks[0]
    # Masked observations can have arbitrarily low behavior probability. Sparse
    # scoring must match the finite dense reference without mutating rollout data.
    batch["rollout_log_probs"][0][1:3] = torch.tensor([-1000.0, -torch.inf])
    actual = logits.clone().requires_grad_()
    loss, metrics = backend.policy_loss_function(args, batch, actual, reducer)
    assert batch["rollout_log_probs"][0][2].isneginf()
    loss.backward()
    torch.testing.assert_close(loss, expected_loss, atol=0, rtol=0)
    torch.testing.assert_close(metrics, expected_metrics, atol=0, rtol=0)
    torch.testing.assert_close(actual.grad, dense.grad, atol=0, rtol=0)
    assert torch.count_nonzero(actual.grad)


def test_forward_sort_preserves_step_boundaries_and_restores_output_order():
    from relax.backends.megatron.data import DataIterator

    batch = {"total_lengths": [2, 7, 5, 8, 10], "sample_indices": list(range(5))}
    iterator = DataIterator(batch, micro_batch_size=1)
    iterator.sort_forward_by_length([3, 2])
    order = [iterator.get_next(["sample_indices"])["sample_indices"][0] for _ in range(5)]
    assert order == [1, 2, 0, 4, 3]
    assert training._restore_micro_batch_output_order(order, iterator.micro_batch_indices) == batch["sample_indices"]


def test_hybrid_grpo_plans_sparse_indices_before_upload(monkeypatch):
    from relax.backends.megatron import cp_utils
    from relax.utils.data import stream_dataloader as stream

    # Meta tensors cannot be copied back to CPU. This catches planning after the upload.
    monkeypatch.setattr(stream.device_utils, "make_current_torch_device", lambda: torch.device("meta"))
    monkeypatch.setattr(stream.mpu, "is_pipeline_last_stage", lambda: True)
    monkeypatch.setattr(cp_utils.mpu, "get_context_parallel_world_size", lambda: 1)
    args = _args(
        hybrid=True,
        train_backend="megatron",
        advantage_estimator="grpo",
        compute_advantages_and_returns=True,
        rollout_data_postprocess_path=None,
        bf16=True,
        use_opd=False,
        context_parallel_size=1,
        use_rollout_sampling_replay=False,
        use_rollout_entropy=False,
        use_rollout_indexer_replay=False,
        custom_tis_function_path=None,
        kl_coef=0.0,
    )
    batch = {
        "tokens": [[1, 2, 3, 4], [5, 6, 7]],
        "total_lengths": [4, 3],
        "response_lengths": [3, 2],
        "loss_masks": [[1, 0, 1], torch.ones(2, dtype=torch.int)],
    }
    stream.post_process_rollout_data(args, batch)
    sparse, dense = batch["response_indices"]
    assert all(mask.is_meta for mask in batch["loss_masks"])
    assert sparse.is_meta and sparse.numel() == 2 and dense is None
