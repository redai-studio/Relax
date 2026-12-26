# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Compare cached Search-R1 decoding against a single uncached forward for each full history."""

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from examples.search_r1.benchmark_decode import Result, Turn, decode


@pytest.fixture
def model() -> Qwen2ForCausalLM:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(53)
        config = Qwen2Config(
            vocab_size=97,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=64,
            max_position_embeddings=64,
        )
        return Qwen2ForCausalLM(config).eval()


@torch.inference_mode()
def _check_uncached(model: Qwen2ForCausalLM, turns: list[Turn], results: list[Result]) -> None:
    for turn, result in zip(turns, results, strict=True):
        assert result.ids.shape == result.logprobs.shape == (turn.steps,)
        history = torch.cat((torch.tensor(turn.prompt), result.ids))
        # Each generated token is predicted one position earlier in the unpadded sequence.
        logits = model(history[None, :], use_cache=False).logits[0, len(turn.prompt) - 1 : -1]
        scores, ids = logits.log_softmax(-1).max(-1)
        assert torch.equal(result.ids, ids)
        torch.testing.assert_close(result.logprobs, scores, rtol=0, atol=1e-5)


def test_search_r1_decode_keeps_positions_and_row_identity_after_compaction(model: Qwen2ForCausalLM) -> None:
    # The longest prompt finishes first. The two remaining rows need different left padding.
    turns = [
        Turn((2, 7, 8), 6),
        Turn((3, 4, 5, 6, 7, 8, 9, 10), 1),
        Turn((9, 2, 7, 8, 5), 3),
    ]
    _check_uncached(model, turns, decode(model, turns))


@pytest.mark.parametrize(
    ("turns", "prefill_positions"),
    [
        # The shortest prompt is a prefix of both others. Keep its last token for logits, then pad to four.
        ([Turn((1, 2, 3, 4, 5), 4), Turn((1, 2, 3, 4, 5, 6, 7, 8), 1), Turn((1, 2, 3, 4, 5, 9), 3)], 4 + 3 * 4),
        # A mismatch ends reuse even when the last two tokens match.
        ([Turn((1, 2, 3, 4, 5, 6), 2), Turn((1, 2, 3, 9, 5, 6), 3)], 3 + 2 * 3),
        # Padding to the longest suffix would cost more than independent prefills.
        ([Turn((1, 2, 3), 2), Turn((1, 2, 4, 5, 6, 7, 8), 2)], 3 + 7),
        # Interleaved groups have different widths. The widest row finishes before either group drains.
        (
            [
                Turn((1, 2, 3, 4), 3),
                Turn((7, 2, 3, 4, 5, 6, 7, 8), 1),
                Turn((1, 2, 3, 9, 8), 4),
                Turn((7, 2, 3, 4, 5, 9), 2),
            ],
            (3 + 2 * 2) + (5 + 2 * 3),
        ),
    ],
)
def test_search_r1_decode_shares_exact_prefixes_only_when_prefill_positions_decrease(
    model: Qwen2ForCausalLM, turns: list[Turn], prefill_positions: int
) -> None:
    processed = 0

    def count_positions(module, args, kwargs):
        nonlocal processed
        processed += kwargs["input_ids"].numel()

    with model.register_forward_pre_hook(count_positions, with_kwargs=True):
        results = decode(model, turns, share_prefix=True)
    # The first generated token uses the prompt's final logits.
    assert processed == prefill_positions + sum(t.steps - 1 for t in turns)
    _check_uncached(model, turns, results)


def test_search_r1_decode_checks_padded_context_before_prefill(model: Qwen2ForCausalLM) -> None:
    # Both histories fit separately, but the physical cache would need more than 64 positions.
    with pytest.raises(ValueError, match="Padded replay"):
        decode(model, [Turn((1,) * 62, 1), Turn((2,), 5)])
