# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Production bypass and loss dispatch for chunked SFT.

Numerical loss and gradient checks live in test_sft_chunked_checkpoint.py.
These tests cover output-layer discovery, MTP call handling, flag restoration,
and sequence-parallel gather behavior.
"""

from __future__ import annotations

from argparse import Namespace

import pytest
import torch

from relax.engine.sft.runtime import should_use_sft_chunked


try:
    from relax.backends.megatron import loss as _loss_mod
    from relax.backends.megatron.loss import sft_loss_function_chunked
    from relax.backends.megatron.model import (
        _bypass_output_layer,
        _find_lm_output_layer,
    )
except ImportError as exc:
    pytest.skip(f"relax.backends.megatron unavailable: {exc}", allow_module_level=True)


class _FakeLmHead(torch.nn.Module):
    """ColumnParallelLinear-ish stand-in.

    ``sequence_parallel=False`` so the bypass skips the SP gather and we don't
    need ``mpu`` initialized.
    """

    def __init__(self, in_features: int = 4, out_features: int = 8):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(out_features, in_features) * 0.02)
        self.sequence_parallel = False
        self.tp_group = object()  # truthy: short-circuits the `or mpu.get_...()` fallback

    def forward(self, input_, weight=None, runtime_gather_output=None):
        w = weight if weight is not None else self.weight
        return torch.nn.functional.linear(input_, w), None


class _FakeBridgeVL(torch.nn.Module):
    """language_model.output_layer — exercises the VL-wrapper walk."""

    def __init__(self):
        super().__init__()
        self.language_model = torch.nn.Module()
        self.language_model.output_layer = _FakeLmHead()


class _FakeDDP(torch.nn.Module):
    """`.module` unwrap step."""

    def __init__(self, inner: torch.nn.Module):
        super().__init__()
        self.module = inner


def test_find_lm_output_layer_plain():
    class Plain(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.output_layer = _FakeLmHead()

    m = Plain()
    assert _find_lm_output_layer(m) is m.output_layer


def test_find_lm_output_layer_through_ddp():
    inner = _FakeBridgeVL()
    wrapped = _FakeDDP(inner)
    assert _find_lm_output_layer(wrapped) is inner.language_model.output_layer


def test_find_lm_output_layer_none_when_absent():
    class Empty(torch.nn.Module):
        pass

    assert _find_lm_output_layer(Empty()) is None


def test_bypass_returns_input_unchanged_during_model_forward():
    """Inside the bypass, output_layer.forward must be a passthrough."""
    head = _FakeLmHead(in_features=4, out_features=8)

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.output_layer = head

    m = M()
    x = torch.randn(3, 4)
    with _bypass_output_layer(m) as lm_head_forward:
        y, bias = m.output_layer(x)
        # passthrough returns (input, None) — no matmul applied
        assert torch.equal(y, x)
        assert bias is None
        # the yielded callable still does the real matmul
        z, _ = lm_head_forward(x)
        assert z.shape == (3, 8)
        torch.testing.assert_close(z, x @ head.weight.t())


def test_bypass_preserves_mtp_heads_and_defers_only_main_head():
    """MTP depths use the real output layer; only the following main call is
    bypassed."""
    head = _FakeLmHead(in_features=4, out_features=8)

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.output_layer = head

    m = M()
    x = torch.randn(3, 4)
    expected = x @ head.weight.t()

    with _bypass_output_layer(m, mtp_output_layer_calls=2) as lm_head_forward:
        mtp_1, _ = m.output_layer(x)
        mtp_2, _ = m.output_layer(x)
        main_hidden, main_bias = m.output_layer(x)

        torch.testing.assert_close(mtp_1, expected)
        torch.testing.assert_close(mtp_2, expected)
        assert torch.equal(main_hidden, x)
        assert main_bias is None

        main_logits, _ = lm_head_forward(main_hidden)
        torch.testing.assert_close(main_logits, expected)


def test_bypass_preserves_functional_mtp_head_call():
    """Relax's patched MTP path uses torch.func.functional_call for its
    detached head."""
    head = _FakeLmHead(in_features=4, out_features=8)

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.output_layer = head

    m = M()
    x = torch.randn(3, 4)
    detached_params = {name: param.detach() for name, param in head.named_parameters()}

    with _bypass_output_layer(m, mtp_output_layer_calls=1) as lm_head_forward:
        mtp_logits, _ = torch.func.functional_call(
            head,
            detached_params,
            (x,),
            {"runtime_gather_output": None},
        )
        main_hidden, _ = m.output_layer(x)
        main_logits, _ = lm_head_forward(main_hidden)

    torch.testing.assert_close(mtp_logits, x @ head.weight.t())
    torch.testing.assert_close(main_logits, x @ head.weight.t())


def test_bypass_rejects_mtp_call_count_mismatch_and_restores_forward():
    """Fail clearly if MCore no longer calls the head once per configured MTP
    depth."""
    head = _FakeLmHead(in_features=4, out_features=8)

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.output_layer = head

    m = M()
    x = torch.randn(3, 4)
    with pytest.raises(RuntimeError, match="main output_layer was not reached"):
        with _bypass_output_layer(m, mtp_output_layer_calls=1):
            m.output_layer(x)  # Consumed as the expected MTP call; main call is missing.

    logits, _ = m.output_layer(x)
    torch.testing.assert_close(logits, x @ head.weight.t())


def test_bypass_reuses_explicit_main_weight_for_tied_embeddings():
    """The deferred main call supplies the shared embedding weight for later
    chunks."""

    class TiedHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = None
            self.sequence_parallel = False
            self.tp_group = object()

        def forward(self, input_, weight=None, runtime_gather_output=None):
            assert weight is not None
            return torch.nn.functional.linear(input_, weight), None

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.output_layer = TiedHead()

    m = M()
    x = torch.randn(3, 4)
    shared_weight = torch.nn.Parameter(torch.randn(8, 4))

    with _bypass_output_layer(m) as lm_head_forward:
        main_hidden, _ = m.output_layer(x, weight=shared_weight)
        main_logits, _ = lm_head_forward(main_hidden)

    torch.testing.assert_close(main_logits, x @ shared_weight.t())


def test_bypass_restores_forward_on_exit():
    """After the context exits the layer must compute the real matmul again."""
    head = _FakeLmHead(in_features=4, out_features=8)

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.output_layer = head

    m = M()
    x = torch.randn(3, 4)
    expected = x @ head.weight.t()

    with _bypass_output_layer(m) as _:
        hidden, _ = m.output_layer(x)
        assert torch.equal(hidden, x)

    y, _ = m.output_layer(x)
    torch.testing.assert_close(y, expected)


def test_bypass_restores_after_exception():
    """An exception inside the with-block must still restore forward."""
    head = _FakeLmHead(in_features=4, out_features=8)

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.output_layer = head

    m = M()
    with pytest.raises(RuntimeError):
        with _bypass_output_layer(m):
            raise RuntimeError("boom")

    # forward must work normally after the exception
    x = torch.randn(2, 4)
    y, _ = m.output_layer(x)
    torch.testing.assert_close(y, x @ head.weight.t())


def test_bypass_noop_when_no_output_layer():
    class M(torch.nn.Module):
        pass

    with _bypass_output_layer(M()) as lm_head_forward:
        assert lm_head_forward is None


def test_bypass_chunked_call_handles_fp32_input_against_bf16_weight():
    """Regression: hidden_states arrives in fp32 from the bridge upstream,
    weight is bf16; _chunked_call must downcast input so matmul succeeds.
    Without the dtype align this raises ``expected mat1 and mat2 to have
    the same dtype``.
    """
    head = _FakeLmHead(in_features=4, out_features=8)
    head.weight.data = head.weight.data.to(torch.bfloat16)

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.output_layer = head

    m = M()
    x_fp32 = torch.randn(3, 4, dtype=torch.float32)
    with _bypass_output_layer(m) as lm_head_forward:
        hidden, _ = m.output_layer(x_fp32)
        y, _ = lm_head_forward(hidden)  # would raise without the downcast
    assert y.dtype == torch.bfloat16
    assert y.shape == (3, 8)


def test_bypass_restores_sequence_parallel_flag_after_chunked_call():
    """``_chunked_call`` temporarily sets ``sequence_parallel=False`` and must
    restore the original value on exit (both normal and exceptional)."""
    head = _FakeLmHead(in_features=4, out_features=8)
    head.sequence_parallel = True  # pretend SP is on

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.output_layer = head

    m = M()
    # We can't actually call _chunked_call with SP=True without mpu; instead
    # patch out the SP gather by force-disabling sp_enabled at call time.
    # Just verify the flag is restored after a chunked_call.
    x = torch.randn(2, 4)
    head.sequence_parallel = False  # bypass's sp_enabled is captured here as False
    with _bypass_output_layer(m) as lm_head_forward:
        hidden, _ = m.output_layer(x)
        head.sequence_parallel = True  # simulate concurrent external flip
        lm_head_forward(hidden)
        assert head.sequence_parallel is True, "chunked_call must restore SP flag"


# ---------------------------------------------------------------------------
# 3. Functional checks for the SP gather kwarg, the chunked dispatch chain,
#    and the predicate gate.
# ---------------------------------------------------------------------------


def test_bypass_sp_gather_passes_output_grad_false(monkeypatch):
    """With SP-on, ``_passthrough`` must call
    ``gather_from_sequence_parallel_region`` with
    ``tensor_parallel_output_grad=False``.

    Default ``True`` triggers reduce-scatter backward which double-counts the
    chunked matmul's input-grad AllReduce, scaling every gradient by TP_size
    (observed as ~2× grad_norm on TP=2 — the 2026-06-17 bug). Functional check:
    monkeypatch the gather function with a kwarg-capturing spy and assert.
    """
    head = _FakeLmHead(in_features=4, out_features=8)
    head.sequence_parallel = True  # flip SP on so the gather branch fires

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.output_layer = head

    captured_kwargs: dict = {}

    def spy_gather(input_, **kwargs):
        captured_kwargs.update(kwargs)
        return input_

    # `_bypass_output_layer` does `from megatron.core.tensor_parallel.mappings
    # import gather_from_sequence_parallel_region` lazily inside the function;
    # patching the attribute on that module redirects the import.
    monkeypatch.setattr(
        "megatron.core.tensor_parallel.mappings.gather_from_sequence_parallel_region",
        spy_gather,
    )

    m = M()
    x = torch.randn(3, 4)
    with _bypass_output_layer(m):
        m.output_layer(x)  # routes to patched _passthrough → spy_gather

    assert captured_kwargs.get("tensor_parallel_output_grad") is False, (
        f"_passthrough must pass tensor_parallel_output_grad=False — got "
        f"kwargs={captured_kwargs}. Default True scales backward grads by TP_size."
    )


def test_bypass_can_skip_sp_gather_for_mtp_only_anchor(monkeypatch):
    head = _FakeLmHead(in_features=4, out_features=8)
    head.sequence_parallel = True

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.output_layer = head

    def fail_gather(*_args, **_kwargs):
        raise AssertionError("MTP-only passthrough must not gather sequence-parallel hidden states")

    monkeypatch.setattr(
        "megatron.core.tensor_parallel.mappings.gather_from_sequence_parallel_region",
        fail_gather,
    )

    x = torch.randn(3, 4)
    with _bypass_output_layer(M(), gather_passthrough=False):
        hidden, _ = head(x)

    assert torch.equal(hidden, x)


def test_chunked_loss_delegates_to_get_log_probs_and_entropy(monkeypatch):
    """``sft_loss_function_chunked`` must call ``get_log_probs_and_entropy``
    passing ``lm_head_forward=``.

    Otherwise the chunked path forks from the legacy SFT layout machinery (per-
    sample slicing + CP redistribute) which lives entirely inside
    ``get_log_probs_and_entropy``. Functional check: spy on the dispatched
    helper and assert it receives our marker callable verbatim.
    """
    captured_kwargs: dict = {}

    def spy_glpae(logits, **kwargs):
        captured_kwargs.update(kwargs)
        return torch.empty((0,), device=logits.device), {"log_probs": [torch.zeros(3)]}

    monkeypatch.setattr(_loss_mod, "get_log_probs_and_entropy", spy_glpae)

    lm_head_marker = object()
    args = Namespace(
        opd_norm_mode="tail",
        opd_log_prob_min_clamp=None,
        opd_loss_coef=0.0,
        opd_kl_coef=1.0,
        opd_fkl_entropy_threshold=0.8,
        opd_teacher_key=None,
        qkv_format="thd",
        opd_log_prob_top_k=0,
        calculate_per_token_loss=False,
        megatron_to_hf_mode="raw",
        mtp_only_training=False,
    )
    batch = {
        "unconcat_tokens": [torch.zeros(3, dtype=torch.long)],
        "total_lengths": [3],
        "response_lengths": [3],
        "loss_masks": [torch.ones(3)],
        "max_seq_lens": None,
        "padded_total_lengths": None,
    }
    hidden_states = torch.randn(1, 3, 4)

    sft_loss_function_chunked(
        args,
        batch,
        hidden_states,
        lambda x: x.sum(),
        lm_head_forward=lm_head_marker,
    )

    assert captured_kwargs.get("lm_head_forward") is lm_head_marker, (
        f"sft_loss_function_chunked must thread lm_head_forward into "
        f"get_log_probs_and_entropy — got kwargs={captured_kwargs}."
    )


@pytest.mark.parametrize(
    ("configured_value", "expected"),
    [
        (True, True),
        (False, False),
    ],
)
def test_loss_function_forwards_recompute_checkpoint_mode(monkeypatch, configured_value, expected):
    captured_kwargs: dict = {}

    def spy_checkpoint(_function, *args, **kwargs):
        captured_kwargs.update(kwargs)
        return torch.tensor(1.0), {"loss": torch.tensor(1.0)}

    monkeypatch.setattr(_loss_mod, "checkpoint", spy_checkpoint)
    monkeypatch.setattr(_loss_mod, "get_cp_local_num_tokens", lambda *args, **kwargs: torch.tensor(1))
    monkeypatch.setattr(_loss_mod, "get_sum_of_sample_mean", lambda *args, **kwargs: object())

    args = Namespace(
        opd_norm_mode="tail",
        opd_log_prob_min_clamp=None,
        opd_loss_coef=0.0,
        opd_kl_coef=1.0,
        opd_fkl_entropy_threshold=0.8,
        opd_teacher_key=None,
        recompute_loss_function_use_reentrant=True,
        opd_log_prob_top_k=0,
        loss_type="sft",
        megatron_to_hf_mode="raw",
        advantage_estimator=None,
        task_type="causal_lm",
        recompute_loss_function=True,
        sft_chunked_logits=False,
        qkv_format="thd",
        calculate_per_token_loss=True,
        allgather_cp=False,
        global_batch_size=1,
        mtp_only_training=False,
    )
    if configured_value is not None:
        args.recompute_loss_function_use_reentrant = configured_value
    batch = {
        "total_lengths": [1],
        "response_lengths": [1],
        "loss_masks": [torch.ones(1)],
    }

    _loss_mod.loss_function(args, batch, num_microbatches=1, logits=torch.ones(1))

    assert captured_kwargs["use_reentrant"] is expected


@pytest.mark.parametrize(
    ("loss_type", "chunked_flag", "expected"),
    [
        ("sft", True, True),  # SFT + opt-in → chunked
        ("sft", False, False),  # SFT but didn't opt in → legacy
        ("policy_loss", True, False),  # Not SFT
        ("value_loss", True, False),  # Not SFT
        ("dpo", True, False),
        ("rm", True, False),
    ],
)
def test_should_use_sft_chunked(loss_type, chunked_flag, expected):
    """The chunked-path gate predicate: SFT mode + explicit opt-in.

    Remaining incompatibilities (tied embeddings, combined-1f1b) are enforced
    as hard AssertionErrors in arguments.py.relax_validate_args, so by the time
    we reach this gate sft_chunked_logits=True is guaranteed compatible.
    Functional check on the helper extracted from ``forward_step``.
    """
    args = Namespace(
        opd_log_prob_top_k=0,
        opd_norm_mode="tail",
        opd_log_prob_min_clamp=None,
        opd_loss_coef=0.0,
        opd_kl_coef=1.0,
        opd_fkl_entropy_threshold=0.8,
        opd_teacher_key=None,
        loss_type=loss_type,
        megatron_to_hf_mode="raw",
        sft_chunked_logits=chunked_flag,
        mtp_only_training=False,
    )
    assert should_use_sft_chunked(args) is expected


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_tied_weight_gradients_survive_per_chunk_checkpoint(use_reentrant):
    """Checkpoint recomputation must retain the deferred shared weight."""

    class TiedHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = None
            self.sequence_parallel = False
            self.tp_group = object()

        def forward(self, input_, weight=None, runtime_gather_output=None):
            assert weight is not None
            logits = torch.nn.functional.linear(input_, weight)
            return 30.0 * torch.tanh(logits / 30.0), None

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.output_layer = TiedHead()

    torch.manual_seed(7)
    token_ids = torch.tensor([1, 3, 2, 7, 4, 1, 8])
    labels = torch.arange(token_ids.numel()) % 11
    shared_weight = torch.nn.Parameter(torch.randn(11, 5))
    reference_weight = shared_weight.detach().clone().requires_grad_(True)

    model = M()
    hidden = torch.nn.functional.embedding(token_ids, shared_weight)
    losses = []
    with _bypass_output_layer(model) as lm_head_forward:
        hidden, _ = model.output_layer(hidden, weight=shared_weight)
        for start in range(0, hidden.size(0), 3):
            end = min(start + 3, hidden.size(0))

            def chunk_loss(hidden_chunk, target_chunk):
                logits, _ = lm_head_forward(hidden_chunk)
                return torch.nn.functional.cross_entropy(logits, target_chunk, reduction="sum")

            losses.append(
                torch.utils.checkpoint.checkpoint(
                    chunk_loss,
                    hidden[start:end],
                    labels[start:end],
                    use_reentrant=use_reentrant,
                )
            )
    loss = sum(losses) / token_ids.numel()
    loss.backward()

    reference_hidden = torch.nn.functional.embedding(token_ids, reference_weight)
    reference_logits = torch.nn.functional.linear(reference_hidden, reference_weight)
    reference_logits = 30.0 * torch.tanh(reference_logits / 30.0)
    reference_loss = torch.nn.functional.cross_entropy(reference_logits, labels)
    reference_loss.backward()

    torch.testing.assert_close(loss, reference_loss)
    torch.testing.assert_close(shared_weight.grad, reference_weight.grad, atol=1e-6, rtol=1e-6)


def test_chunked_gpt_sft_projects_mtp_loss_when_draft_is_on_another_stage(monkeypatch):
    from types import SimpleNamespace

    from megatron.core.models.gpt import GPTModel
    from megatron.core.transformer import multi_token_prediction as native

    from relax.backends.megatron.model import _native_mtp_output_calls

    class FusedHead(_FakeLmHead):
        def forward(
            self, input_, weight=None, runtime_gather_output=None, *, output_cross_entropy_loss=False, labels=None
        ):
            logits, bias = super().forward(input_, weight, runtime_gather_output)
            if output_cross_entropy_loss:
                losses = torch.nn.functional.cross_entropy(logits[:, 0], labels[0], reduction="none").unsqueeze(0)
                mtp_losses.append(losses)
                return losses
            return logits, bias

    monkeypatch.setattr(native.MTPLossLoggingHelper, "save_loss_to_tracker", lambda *args, **kwargs: None)
    model = GPTModel.__new__(GPTModel)
    torch.nn.Module.__init__(model)
    model.post_process = True
    model.mtp_process = False
    model.share_embeddings_and_output_weights = False
    model.config = SimpleNamespace(
        mtp_num_layers=1,
        mtp_loss_scaling_factor=1.0,
        cross_entropy_loss_fusion=True,
        cross_entropy_fusion_impl="linear",
        calculate_per_token_loss=False,
        use_mup=False,
    )
    model.output_layer = FusedHead(in_features=3, out_features=7)
    model.pg_collection = SimpleNamespace(cp=None, dp_cp=object())
    model.tp_group = None
    args = Namespace(enable_mtp_training=True, sft_chunked_logits=True)
    main = torch.arange(12).float().reshape(4, 1, 3).requires_grad_()
    draft = main.detach() + 1
    tokens = torch.tensor([[1, 2, 3, 4]])
    shifted = torch.tensor([[2, 3, 4, 0]])
    mtp_losses = []

    def main_output(**kwargs):
        assert kwargs["labels"] is None
        return kwargs["output_layer"](kwargs["hidden_states"])[0]

    # Ett|ttm|L sends main and draft hidden states to a separate loss stage.
    with _bypass_output_layer(model, mtp_output_layer_calls=_native_mtp_output_calls(args, model)) as project:
        output = model._postprocess(
            hidden_states=torch.cat([main, draft]),
            input_ids=tokens,
            position_ids=None,
            labels=None,
            rotary_pos_emb=None,
            rotary_pos_cos=None,
            rotary_pos_sin=None,
            mtp_in_postprocess=False,
            loss_mask=torch.tensor([[1.0, 1.0, 1.0, 0.0]]),
            output_processor=main_output,
            mtp_kwargs={"mtp_labels": shifted, "labels_are_shifted": True},
        )

    expected = torch.nn.functional.cross_entropy(
        (draft @ model.output_layer.weight.T)[:, 0], torch.tensor([3, 4, 0, 0]), reduction="none"
    )
    [mtp_loss] = mtp_losses
    torch.testing.assert_close(mtp_loss[0], expected)
    torch.testing.assert_close(output, main)
    torch.testing.assert_close(project(output)[0], main @ model.output_layer.weight.T)
