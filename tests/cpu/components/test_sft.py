# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Unit tests for SFT producer component (loop-only, no Ray runtime)."""

import json
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import torch

from relax.engine.sft.dataset.streaming import ProcessedSample, apply_oversize_strategy
from relax.engine.sft.runtime import resolve_sft_split_indices
from relax.utils.data.image_refs import SFT_IMAGE_REFS_FIELD
from tests.cpu.engine.sft.dataset.test_streaming import _FakeTokenizer


@pytest.fixture(autouse=True)
def stub_processor_pool_module(monkeypatch):
    module = ModuleType("relax.utils.data.processor_pool")
    module.ProcessorPool = object
    monkeypatch.setitem(sys.modules, "relax.utils.data.processor_pool", module)


def _make_processed(idx: int = 0, n_tokens: int = 8) -> ProcessedSample:
    return ProcessedSample(
        tokens=torch.arange(n_tokens, dtype=torch.long),
        loss_mask=torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.long),
        total_length=n_tokens,
        multimodal_train_inputs=None,
        source_idx=idx,
    )


def _make_args(global_batch_size=4, max_tokens_per_gpu=128, num_rollout=1):
    return SimpleNamespace(
        global_batch_size=global_batch_size,
        max_tokens_per_gpu=max_tokens_per_gpu,
        context_parallel_size=1,
        num_rollout=num_rollout,
        prompt_data="/fake/train.jsonl",
        input_key="messages",
        label_key=None,
        multimodal_keys=None,
        metadata_key="metadata",
        tool_key=None,
        system_prompt=None,
        eval_prompt_data=None,
        eval_size=None,
        sft_prefetch_buffer_size=0,
        sft_prefetch_chunk_size=32,
        sft_prefetch_num_workers=4,
        loss_type="sft",
        tq_config=SimpleNamespace(eval_prompt_data=None, generation_task=None),
        hf_checkpoint="/fake/model",
        start_rollout_id=0,
        seed=42,
        max_staleness=0,
        sft_async_prepack=False,
        sft_image_preprocess_on_rank=False,
        custom_dataset_class_path=None,
        generation_task=None,
    )


def _extract_metric_labels(row):
    return {"domain": row["metadata"]["domain"]}


def test_sft_heldout_read_preserves_existing_custom_dataset_override(tmp_path):
    import struct

    from examples.retool.sft_dataset import AuthorMaskedSFTDataset
    from relax.components.sft import SFT

    tokens, mask = tmp_path / "tokens.bin", tmp_path / "mask.bin"
    tokens.write_bytes(struct.pack("<4I", 1, 2, 3, 9))
    mask.write_bytes(bytes([0, 1, 1, 1]))
    row = dict(
        positions=4,
        tokens_path=str(tokens),
        mask_path=str(mask),
        token_offset=0,
        mask_offset=0,
        assistant_loss_tokens=3,
        eos_token_id=9,
        supervised_assistant_EOS=1,
    )
    path = tmp_path / "author.jsonl"
    path.write_text((json.dumps(row) + "\n") * 2)
    dataset = AuthorMaskedSFTDataset(str(path), capacity=8, prefetch_max_cached=0)
    cls = SFT.func_or_class
    service = cls.__new__(cls)
    service._dataset, service._eval_indices, service._eval_dataset = dataset, (1, 0), None
    try:
        samples = service._build_eval_batches()
        assert [sample.source_idx for sample in samples] == [1, 0]
        assert [sample.tokens.tolist() for sample in samples] == [[1, 2, 3, 9]] * 2
        assert [sample.loss_mask.tolist() for sample in samples] == [[0, 1, 1, 1]] * 2
    finally:
        dataset.stop()


@pytest.mark.parametrize("eval_mode", ["separate", "split", "remote-split"])
def test_sft_eval_skips_training_group_extraction(tmp_path, monkeypatch, eval_mode):
    from relax.components import sft as sft_module
    from relax.engine.sft.dataset.streaming import pack_samples_for_tq
    from relax.utils import misc
    from relax.utils.training.metadata_metrics import METADATA_GROUP_FIELD, decode_metadata_groups

    args = _make_args(global_batch_size=2)
    args.sft_metric_groups = {"extractor": f"{__name__}._extract_metric_labels"}
    train_path = tmp_path / "train.jsonl"
    eval_path = tmp_path / "eval.jsonl"
    train_indices, eval_indices = resolve_sft_split_indices(6, 2, args.seed)
    rows = [
        {
            "messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}],
            "metadata": {"domain": "math"},
        }
        for _ in range(6)
    ]
    eval_rows = [{**rows[i], "metadata": {"domain": 42}} for i in eval_indices]
    if eval_mode == "separate":
        args.eval_prompt_data = ["heldout", str(eval_path)]
    else:
        args.eval_size = 2
        for i in eval_indices:
            rows[i] = {**rows[i], "metadata": {"domain": 42}}
    train_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    eval_path.write_text("".join(json.dumps(row) + "\n" for row in eval_rows))
    args.prompt_data = str(train_path)
    monkeypatch.setattr(sft_module, "prepare_model_maybe_update_args", lambda *a, **kw: None)
    monkeypatch.setattr(sft_module, "load_tokenizer", lambda *a, **kw: _FakeTokenizer())
    monkeypatch.setattr(sft_module, "ProcessorPool", lambda *a, **kw: None)
    monkeypatch.setattr(sft_module, "_resolve_pad_token_ids_from_config", lambda *a, **kw: frozenset())
    monkeypatch.setattr(sft_module, "print_first_sample", lambda **kw: None)
    loader = MagicMock(wraps=misc.load_function)
    monkeypatch.setattr(misc, "load_function", loader)
    cls = sft_module.SFT.func_or_class
    service = cls.__new__(cls)
    service.config, service.step = args, 0
    service._dataset = service._eval_dataset = service._eval_indices = None
    service._batch_producers = []
    service._train_size = 0
    service._logger_instance = MagicMock()
    service._should_use_remote_batch_producer = lambda: eval_mode == "remote-split"
    service._init_remote_batch_producers = lambda: setattr(service, "_train_size", len(train_indices))
    service._init_data_pipeline()
    try:
        assert loader.call_count == (0 if eval_mode == "remote-split" else 1)
        if eval_mode != "remote-split":
            train_samples, _ = service._dataset.get_batch(2)
            payload = pack_samples_for_tq(train_samples)
            assert decode_metadata_groups(payload[METADATA_GROUP_FIELD]) == [{"domain": "math"}] * 2
        eval_samples = service._build_eval_batches()
        assert len(eval_samples) == 2
        assert all(sample.metric_groups is None for sample in eval_samples)
        assert METADATA_GROUP_FIELD not in pack_samples_for_tq(eval_samples)
        if eval_mode == "split":
            with pytest.raises(ValueError, match="nonempty string"):
                service._dataset._process_one(eval_indices[0])
    finally:
        service._dataset.stop()
        if service._eval_dataset is not None:
            service._eval_dataset.stop()


def _patch_pipeline_dependencies(monkeypatch, n_samples: int = 8):
    fake_processed = [_make_processed(i) for i in range(n_samples)]

    fake_ds = MagicMock()
    fake_ds.__len__ = MagicMock(return_value=len(fake_processed))
    fake_ds.shuffle = MagicMock(return_value=None)
    fake_ds.restrict_training_size = MagicMock(return_value=None)
    fake_ds.restrict_training_indices = MagicMock(return_value=None)
    fake_ds.stop = MagicMock(return_value=None)
    fake_ds.index_manager = SimpleNamespace(current_epoch=0, eval_prompt_data=None, generation_task=None)

    async def _get_batch_async(n):
        return fake_processed[:n], False

    fake_ds.get_batch_async = AsyncMock(side_effect=_get_batch_async)
    fake_ds.get_batch_in_order = MagicMock(side_effect=lambda start, n: fake_processed[start : start + n])
    fake_ds.get_batch_by_indices = MagicMock(side_effect=lambda indices: [fake_processed[i] for i in indices])

    fake_tok = MagicMock()
    fake_tok.chat_template = "{% generation %}assistant{% endgeneration %}"

    monkeypatch.setattr("relax.components.sft.SFTStreamingDataset", lambda **kw: fake_ds)
    monkeypatch.setattr("relax.components.sft.load_tokenizer", lambda *a, **kw: fake_tok)
    monkeypatch.setattr("relax.components.sft.ProcessorPool", MagicMock())
    monkeypatch.setattr("relax.components.sft._resolve_pad_token_ids_from_config", lambda *a, **kw: frozenset())
    monkeypatch.setattr("relax.components.sft.print_first_sample", lambda **kw: None)
    return fake_ds, fake_tok


def test_sft_eval_size_randomly_splits_and_restricts_the_shuffled_train_pool(monkeypatch):
    from relax.components.sft import SFT

    fake_ds, _ = _patch_pipeline_dependencies(monkeypatch, n_samples=10)
    monkeypatch.setattr("relax.components.sft.attach_tq_client", MagicMock())

    args = _make_args(global_batch_size=2)
    args.eval_size = 0.2
    SFTCls = SFT.func_or_class
    sft = SFTCls.__new__(SFTCls)
    sft.config = args
    sft.role = "sft"
    sft.step = 0
    sft._dataset = None
    sft._eval_dataset = None
    sft._eval_indices = None
    sft._train_size = 0
    sft._tokenizer = None
    sft._processor_pool = None
    sft._logger_instance = None

    sft._init_data_pipeline()

    train_indices, eval_indices = resolve_sft_split_indices(10, 0.2, seed=args.seed)
    assert sft._train_size == 8
    assert sft._eval_indices == eval_indices
    assert eval_indices != (8, 9)
    fake_ds.restrict_training_indices.assert_called_once_with(train_indices, dataset_seed_offset=1)
    fake_ds.shuffle.assert_called_once_with(0, position=0)

    assert [sample.source_idx for sample in sft._build_eval_batches()] == list(eval_indices)
    fake_ds.get_batch_by_indices.assert_called_once_with(eval_indices)


@pytest.mark.parametrize("loss_type", ["dpo", "rm"])
@pytest.mark.parametrize("oversize_strategy", [None, "truncate_right", "custom"])
def test_preference_datasets_receive_oversize_policy(monkeypatch, loss_type, oversize_strategy):
    from relax.components import sft as sft_module

    fake_ds, _ = _patch_pipeline_dependencies(monkeypatch)
    dataset_factory = MagicMock(return_value=fake_ds)
    custom_fn = MagicMock()
    load_custom_fn = MagicMock(return_value=custom_fn)
    monkeypatch.setattr(sft_module, "PreferenceStreamingDataset", dataset_factory)
    monkeypatch.setattr(sft_module, "load_function", load_custom_fn)
    args = _make_args()
    args.loss_type = loss_type
    args.preference_chosen_key = "chosen"
    args.preference_rejected_key = "rejected"
    args.preference_max_length = 1024
    args.preference_max_completion_length = 512
    if oversize_strategy is not None:
        args.sft_oversize_strategy = oversize_strategy
    args.sft_oversize_custom_function_path = "test.custom"
    args.eval_prompt_data = ["heldout", "/fake/eval.jsonl"]
    sft = sft_module.SFT.func_or_class.__new__(sft_module.SFT.func_or_class)
    sft.config = args
    sft.step = 0
    sft._dataset = None
    sft._processor_pool = None
    sft._logger_instance = MagicMock()

    sft._init_data_pipeline()

    calls = dataset_factory.call_args_list
    assert [call.kwargs["path"] for call in calls] == [args.prompt_data, ["/fake/eval.jsonl"]]
    for call in calls:
        assert call.kwargs["oversize_strategy"] == (oversize_strategy or "keep")
        assert call.kwargs["oversize_custom_fn"] is (custom_fn if oversize_strategy == "custom" else None)
        assert call.kwargs["pair_capacity"] == args.max_tokens_per_gpu
    if oversize_strategy == "custom":
        load_custom_fn.assert_called_once_with("test.custom")
    else:
        load_custom_fn.assert_not_called()


@pytest.mark.parametrize(
    ("per_rank", "short_row", "longest"),
    [
        (9216, 18432, 32768),
        (8100, 16128, 32384),  # The next token pads the row to 32512, or 8128 tokens per rank.
    ],
)
def test_sft_skip_limits_individual_sequences_without_shrinking_kv_batches(
    tmp_path, monkeypatch, per_rank, short_row, longest
):
    from relax.backends.fsdp_turbo.turbo_config_utils import resolve_sft_sample_limit
    from relax.components import sft as sft_module
    from relax.utils.data.length_sorted_rounds import round_microbatches

    path = tmp_path / "rows.jsonl"
    lengths = [short_row, short_row, longest, longest + 1]
    with path.open("w") as stream:
        for length in lengths:
            messages = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A" * (length - 1)}]
            stream.write(json.dumps({"messages": messages}) + "\n")

    args = _make_args(max_tokens_per_gpu=per_rank)
    args.train_backend = "fsdp_turbo"
    args.context_parallel_size = 4
    args.turbo_config = json.dumps(
        {
            "distributed": {"kv_allgather_parallel_size": 4},
            "data": {"max_seq_length": 32768},
            "relax_performance": {"sft_limit_to_max_seq_length": True},
        }
    )
    args.sft_oversize_strategy = "skip"
    args.sft_max_sample_length = resolve_sft_sample_limit(args)
    args.prompt_data = str(path)
    args.eval_prompt_data = ["heldout", str(path)]
    monkeypatch.setattr(sft_module, "load_tokenizer", lambda *a, **kw: _FakeTokenizer())
    monkeypatch.setattr(sft_module, "ProcessorPool", lambda *a, **kw: None)
    monkeypatch.setattr(sft_module, "_resolve_pad_token_ids_from_config", lambda *a, **kw: frozenset())
    monkeypatch.setattr(sft_module, "print_first_sample", lambda **kw: None)

    service = sft_module.SFT.func_or_class.__new__(sft_module.SFT.func_or_class)
    service.config, service.step = args, 0
    service._dataset = service._processor_pool = None
    service._logger_instance = MagicMock()
    service._init_data_pipeline()
    try:
        for dataset in (service._dataset, service._eval_dataset):
            rows = dataset.get_batch_by_indices(range(4))
            assert [row.total_length for row in rows] == [short_row, short_row, longest]
            budget = args.max_tokens_per_gpu * args.context_parallel_size
            assert round_microbatches([[row.total_length for row in rows]], 4, 3, budget, rank=0) == [[0, 1], [2]]
    finally:
        service._dataset.stop()
        service._eval_dataset.stop()


def test_sft_sequence_limit_is_bound_for_train_and_eval(monkeypatch):
    from relax.components import sft as sft_module

    fake_ds, _ = _patch_pipeline_dependencies(monkeypatch)
    dataset_factory = MagicMock(return_value=fake_ds)
    monkeypatch.setattr(sft_module, "SFTStreamingDataset", dataset_factory)
    hooks = {}
    for limit in (16, 24):
        args = _make_args(max_tokens_per_gpu=8)
        args.seq_length = limit
        args.sft_oversize_strategy = "custom"
        args.sft_oversize_custom_function_path = "relax.engine.sft.dataset.oversize.keep_within_sequence_limit"
        args.eval_prompt_data = ["heldout", "/fake/eval.jsonl"]
        sft = sft_module.SFT.func_or_class.__new__(sft_module.SFT.func_or_class)
        sft.config = args
        sft.step = 0
        sft._dataset = None
        sft._processor_pool = None
        sft._logger_instance = MagicMock()
        sft._init_data_pipeline()
        train_call, eval_call = dataset_factory.call_args_list[-2:]
        assert [call.kwargs["path"] for call in (train_call, eval_call)] == [args.prompt_data, ["/fake/eval.jsonl"]]
        hooks[limit] = train_call.kwargs["oversize_custom_fn"]
        assert eval_call.kwargs["oversize_custom_fn"] is hooks[limit]

    for limit, hook in hooks.items():
        for length in (16, 17, 24, 25):
            tokens = torch.arange(length)
            loss_mask = (tokens % 3 == 0).long()
            result = apply_oversize_strategy(
                tokens=tokens, loss_mask=loss_mask, capacity=8, strategy="custom", custom_fn=hook, idx=0
            )
            if length > limit:
                assert result is None
            else:
                assert result[0] is tokens
                assert result[1] is loss_mask


@pytest.mark.parametrize("accepts_kwargs", [False, True])
def test_sft_custom_hook_keeps_existing_arguments(monkeypatch, accepts_kwargs):
    from relax.components import sft as sft_module

    def legacy_hook(*, tokens, loss_mask, capacity, idx):
        assert capacity == 8 and idx == 7
        return tokens, loss_mask

    def kwargs_hook(**kwargs):
        return legacy_hook(**kwargs)

    hook = kwargs_hook if accepts_kwargs else legacy_hook
    monkeypatch.setattr(sft_module, "load_function", lambda _: hook)
    args = _make_args()
    args.sft_oversize_strategy = "custom"
    args.sft_oversize_custom_function_path = "test.custom"
    configured = sft_module._resolve_sft_dataset_options(args)["oversize_custom_fn"]
    tokens = torch.arange(9)
    result = apply_oversize_strategy(
        tokens=tokens, loss_mask=tokens, capacity=8, strategy="custom", custom_fn=configured, idx=7
    )
    assert configured is hook
    assert result[0] is tokens and result[1] is tokens


@pytest.mark.asyncio
async def test_sft_buffer_excludes_paused_time_but_times_out_after_resume(tmp_path, monkeypatch):
    from relax.components import sft as module

    clock = 0
    marker = tmp_path / "training-paused"
    marker.touch()

    async def query():
        nonlocal clock
        clock += 1
        return ["sft_0"]

    async def advance(seconds):
        nonlocal clock
        clock += seconds
        if clock >= 660:
            marker.unlink(missing_ok=True)
        assert clock < 730

    loop = SimpleNamespace(time=lambda: clock)
    monkeypatch.setattr(module, "asyncio", SimpleNamespace(get_event_loop=lambda: loop, sleep=advance))
    cls = module.SFT.func_or_class
    producer = cls.__new__(cls)
    producer.config = _make_args()
    producer.config.sft_updates = {"directory": str(tmp_path)}
    producer.config.sft_tq_timeout_minutes = 1
    producer.step = 1
    producer._stop_event = MagicMock()
    producer._stop_event.is_set.return_value = False
    producer._logger_instance = MagicMock()
    producer.data_system_client = SimpleNamespace(async_get_partition_list=query)
    with pytest.raises(TimeoutError, match="buffer stuck"):
        await producer._wait_for_buffer_capacity()
    assert 720 <= clock <= 721


@pytest.mark.asyncio
@pytest.mark.parametrize("image_preprocess_on_rank", [False, True])
async def test_sft_step_pushes_one_batch_to_tq(monkeypatch, image_preprocess_on_rank):
    from relax.components.sft import SFT

    _patch_pipeline_dependencies(monkeypatch)

    fake_client = MagicMock()
    fake_client.async_put = AsyncMock(return_value=None)
    monkeypatch.setattr("relax.components.sft.attach_tq_client", lambda *a, **kw: fake_client)

    args = _make_args(global_batch_size=4)
    args.sft_image_preprocess_on_rank = image_preprocess_on_rank
    SFTCls = SFT.func_or_class
    sft = SFTCls.__new__(SFTCls)
    sft.config = args
    sft.role = "sft"
    sft._healthy = True
    sft.step = 0
    sft.data_system_client = fake_client
    sft._dataset = None
    sft._eval_dataset = None
    sft._eval_indices = None
    sft._train_size = 0
    sft._tokenizer = None
    sft._processor_pool = None
    sft._logger_instance = None
    sft._stop_event = MagicMock()
    sft._stop_event.is_set = MagicMock(return_value=False)

    sft._init_data_pipeline()
    await sft._produce_one_step()
    assert fake_client.async_put.await_count == 1
    args_call, kwargs_call = fake_client.async_put.call_args
    pushed_data = kwargs_call.get("data")
    assert "tokens" in pushed_data
    assert "loss_masks" in pushed_data
    assert "total_lengths" in pushed_data
    assert "response_lengths" in pushed_data
    if image_preprocess_on_rank:
        assert list(pushed_data[SFT_IMAGE_REFS_FIELD]) == [None] * 4
    else:
        assert SFT_IMAGE_REFS_FIELD not in pushed_data
    assert kwargs_call.get("partition_id") == "sft_0"
    assert kwargs_call.get("custom_meta") == [{"total_lengths": 8}] * 4


@pytest.mark.asyncio
async def test_sft_step_pushes_sharded_batches_to_tq(monkeypatch):
    from relax.components.sft import SFT, _sft_train_partitions_in_flight

    _patch_pipeline_dependencies(monkeypatch)
    monkeypatch.setenv("RELAX_SFT_TQ_SHARDS", "2")
    monkeypatch.setattr("relax.components.sft.ray.is_initialized", lambda: False)

    fake_client = MagicMock()
    fake_client.async_put = AsyncMock(return_value=None)
    monkeypatch.setattr("relax.components.sft.attach_tq_client", lambda *a, **kw: fake_client)

    args = _make_args(global_batch_size=4)
    args.sft_image_preprocess_on_rank = True
    args.sft_async_prepack = True
    SFTCls = SFT.func_or_class
    sft = SFTCls.__new__(SFTCls)
    sft.config = args
    sft.role = "sft"
    sft._healthy = True
    sft.step = 0
    sft.data_system_client = fake_client
    sft._dataset = None
    sft._eval_dataset = None
    sft._eval_indices = None
    sft._train_size = 0
    sft._tokenizer = None
    sft._processor_pool = None
    sft._logger_instance = None
    sft._stop_event = MagicMock()
    sft._stop_event.is_set = MagicMock(return_value=False)
    sft._runtime_env = None

    sft._init_data_pipeline()
    await sft._produce_one_step()

    assert fake_client.async_put.await_count == 2
    seen_partitions = [c.kwargs.get("partition_id") for c in fake_client.async_put.call_args_list]
    assert seen_partitions == ["sft_0_shard_0_of_2", "sft_0_shard_1_of_2"]
    seen_meta = [c.kwargs.get("custom_meta") for c in fake_client.async_put.call_args_list]
    assert seen_meta == [[{"total_lengths": 8}] * 2, [{"total_lengths": 8}] * 2]
    for call in fake_client.async_put.call_args_list:
        assert list(call.kwargs["data"][SFT_IMAGE_REFS_FIELD]) == [None, None]
    assert _sft_train_partitions_in_flight(seen_partitions) == 1


@pytest.mark.parametrize(
    ("attribute", "value"),
    [
        ("task_type", "seq_cls"),
    ],
)
def test_sft_remote_batch_producer_falls_back_for_target_only_modes(monkeypatch, attribute, value):
    from relax.components.sft import SFT

    monkeypatch.setenv("RELAX_SFT_TQ_SHARDS", "2")
    monkeypatch.setattr("relax.components.sft.ray.is_initialized", lambda: True)

    args = _make_args(global_batch_size=4)
    args.sft_async_prepack = True
    setattr(args, attribute, value)
    SFTCls = SFT.func_or_class
    sft = SFTCls.__new__(SFTCls)
    sft.config = args
    sft._logger_instance = MagicMock()

    assert sft._should_use_remote_batch_producer() is False


def test_sft_remote_batch_producer_allows_eval_size(monkeypatch):
    from relax.components.sft import SFT

    monkeypatch.setenv("RELAX_SFT_TQ_SHARDS", "2")
    monkeypatch.setattr("relax.components.sft.ray.is_initialized", lambda: True)

    args = _make_args(global_batch_size=4)
    args.sft_async_prepack = True
    args.eval_size = 0.25
    SFTCls = SFT.func_or_class
    sft = SFTCls.__new__(SFTCls)
    sft.config = args
    sft._logger_instance = MagicMock()

    assert sft._should_use_remote_batch_producer() is True


def test_sft_remote_batch_producer_resolves_model_on_its_node(monkeypatch):
    from relax.components import sft as sft_module

    call_order = []
    fake_client = MagicMock()
    fake_tokenizer = MagicMock()

    def _prepare_model(config, *, completeness):
        call_order.append("prepare")
        assert completeness == "metadata"
        config.hf_checkpoint = "/dev/shm/resolved-sft-model"

    def _load_tokenizer(path, **kwargs):
        call_order.append("tokenizer")
        assert path == "/dev/shm/resolved-sft-model"
        assert kwargs == {"trust_remote_code": True}
        return fake_tokenizer

    class _FakeIndexManager:
        total_size = 4

        def __init__(self):
            self.current_epoch = -1
            self.position = 0
            self.indices = list(range(self.total_size))

        def shuffle(self, epoch):
            self.current_epoch = epoch
            self.position = 0
            self.indices = list(range(self.total_size))

    fake_dataset = MagicMock()
    fake_dataset.__len__ = MagicMock(return_value=4)
    fake_dataset.index_manager = _FakeIndexManager()
    fake_dataset._prefetch = None

    monkeypatch.setattr(sft_module, "attach_tq_client", MagicMock(return_value=fake_client))
    monkeypatch.setattr(sft_module, "prepare_model_maybe_update_args", _prepare_model)
    monkeypatch.setattr(sft_module, "load_tokenizer", _load_tokenizer)
    processor_pool = MagicMock()
    monkeypatch.setattr(sft_module, "ProcessorPool", processor_pool)
    monkeypatch.setattr(sft_module, "_resolve_pad_token_ids_from_config", MagicMock(return_value=frozenset()))
    create_dataset = MagicMock(return_value=fake_dataset)
    monkeypatch.setattr(sft_module, "_create_sft_train_dataset", create_dataset)

    args = _make_args(global_batch_size=2)
    args.video_fps = 1.25
    args.video_fps_max_frames = 6
    args.video_max_token_num = 20
    producer_cls = sft_module._SFTBatchProducerActor.__ray_metadata__.modified_class
    producer = producer_cls(args, shard_id=0, num_shards=2, prefetch_num_workers=1)

    state = producer.initialize(start_step=0)

    assert call_order == ["prepare", "tokenizer"]
    assert args.hf_checkpoint == "/dev/shm/resolved-sft-model"
    assert state["train_size"] == 4
    assert create_dataset.call_args.kwargs["task_type"] == "causal_lm"
    media_config = processor_pool.call_args.kwargs["multimodal_config"]
    assert (media_config.video_fps, media_config.video_fps_max_frames, media_config.video_max_token_num) == (
        1.25,
        6,
        20,
    )


def test_sft_remote_batch_producer_restricts_train_pool_for_eval_size(monkeypatch):
    from relax.components import sft as sft_module

    class _FakeIndexManager:
        total_size = 10

        def __init__(self):
            self.current_epoch = -1
            self.position = 0
            self.indices = list(range(self.total_size))

        def shuffle(self, epoch):
            self.current_epoch = epoch
            self.position = 0
            self.indices = list(range(self.total_size))

    fake_dataset = MagicMock()
    fake_dataset.__len__ = MagicMock(return_value=10)
    fake_dataset.index_manager = _FakeIndexManager()
    fake_dataset._prefetch = None

    monkeypatch.setattr(sft_module, "attach_tq_client", MagicMock())
    monkeypatch.setattr(sft_module, "prepare_model_maybe_update_args", MagicMock())
    monkeypatch.setattr(sft_module, "load_tokenizer", MagicMock(return_value=MagicMock()))
    monkeypatch.setattr(sft_module, "ProcessorPool", MagicMock())
    monkeypatch.setattr(sft_module, "_resolve_pad_token_ids_from_config", MagicMock(return_value=frozenset()))
    monkeypatch.setattr(sft_module, "_create_sft_train_dataset", MagicMock(return_value=fake_dataset))

    args = _make_args(global_batch_size=2)
    args.eval_size = 0.2
    producer_cls = sft_module._SFTBatchProducerActor.__ray_metadata__.modified_class
    producer = producer_cls(args, shard_id=0, num_shards=2, prefetch_num_workers=1)

    state = producer.initialize(start_step=0)

    train_indices, _eval_indices = resolve_sft_split_indices(10, 0.2, seed=args.seed)
    assert state["train_size"] == 8
    fake_dataset.restrict_training_indices.assert_called_once_with(train_indices)


def _make_remote_producer(monkeypatch, sft_module):
    detach = MagicMock()
    monkeypatch.setattr(sft_module, "detach_tq_client", detach)

    args = _make_args(global_batch_size=2)
    producer_cls = sft_module._SFTBatchProducerActor.__ray_metadata__.modified_class
    producer = producer_cls(args, shard_id=0, num_shards=2, prefetch_num_workers=1)
    producer.data_system_client = MagicMock()
    producer._dataset = MagicMock()
    producer._processor_pool = MagicMock()
    return producer, detach


@pytest.mark.asyncio
async def test_sft_remote_batch_producer_detaches_tq_client_on_stop(monkeypatch):
    from relax.components import sft as sft_module

    producer, detach = _make_remote_producer(monkeypatch, sft_module)

    await producer.stop()

    detach.assert_called_once_with()
    assert producer.data_system_client is None
    producer._dataset.stop.assert_called_once_with()
    producer._processor_pool.close.assert_called_once_with()


@pytest.mark.asyncio
async def test_sft_remote_batch_producer_stop_detaches_once_across_repeated_stops(monkeypatch):
    from relax.components import sft as sft_module

    producer, detach = _make_remote_producer(monkeypatch, sft_module)

    await producer.stop()
    await producer.stop()

    detach.assert_called_once_with()
    assert producer.data_system_client is None


@pytest.mark.asyncio
async def test_sft_remote_batch_producer_stop_detaches_when_local_workers_fail(monkeypatch):
    from relax.components import sft as sft_module

    producer, detach = _make_remote_producer(monkeypatch, sft_module)
    producer._dataset.stop.side_effect = RuntimeError("worker join failed")

    with pytest.raises(RuntimeError, match="worker join failed"):
        await producer.stop()

    detach.assert_called_once_with()
    assert producer.data_system_client is None


def test_sft_remote_batch_producer_detaches_tq_client_on_actor_teardown(monkeypatch):
    from relax.components import sft as sft_module

    producer, detach = _make_remote_producer(monkeypatch, sft_module)

    # Graceful actor teardown without a stop() call must still release the shard's
    # TQ client instead of leaving its segment until client_ttl.
    producer.__del__()

    detach.assert_called_once_with()
    assert producer.data_system_client is None


@pytest.mark.asyncio
async def test_sft_remote_batch_producer_reprimes_before_second_step(monkeypatch):
    from relax.components import sft as sft_module

    class _FakeIndexManager:
        total_size = 16

        def __init__(self):
            self.current_epoch = 0
            self.position = 0
            self.indices = list(range(self.total_size))

        def shuffle(self, epoch):
            if epoch != self.current_epoch:
                self.current_epoch = epoch
                self.position = 0
                self.indices = list(range(self.total_size))

    class _FakeDataset:
        def __init__(self):
            self.index_manager = _FakeIndexManager()
            self._prefetch = MagicMock()

        async def get_batch_async(self, batch_size):
            start = self.index_manager.position
            self.index_manager.position += batch_size
            return [_make_processed(idx) for idx in range(start, start + batch_size)], False

    monkeypatch.setattr(sft_module, "print_first_sample", MagicMock())
    args = _make_args(global_batch_size=4)
    args.sft_image_preprocess_on_rank = True
    producer_cls = sft_module._SFTBatchProducerActor.__ray_metadata__.modified_class
    producer = producer_cls(args, shard_id=0, num_shards=2, prefetch_num_workers=1)
    producer._dataset = _FakeDataset()
    producer._tokenizer = MagicMock()
    producer.data_system_client = MagicMock()
    producer.data_system_client.async_put = AsyncMock()
    producer._train_size = 16

    await producer.produce_partition(0, "sft_0_shard_0_of_2", 4, False)
    producer._dataset._prefetch.set_index_order.assert_not_called()

    await producer.produce_partition(1, "sft_1_shard_0_of_2", 4, False)
    producer._dataset._prefetch.set_index_order.assert_called_once_with([4, 5])
    assert producer.data_system_client.async_put.await_count == 2
    for call in producer.data_system_client.async_put.await_args_list:
        assert list(call.kwargs["data"][SFT_IMAGE_REFS_FIELD]) == [None, None]


def test_sft_remote_eval_size_initializes_eval_dataset_without_train_overlap(monkeypatch):
    from relax.components import sft as sft_module
    from relax.components.sft import SFT

    fake_ds, _ = _patch_pipeline_dependencies(monkeypatch, n_samples=10)
    processor_pool = sft_module.ProcessorPool
    monkeypatch.setenv("RELAX_SFT_TQ_SHARDS", "2")
    monkeypatch.setattr("relax.components.sft.ray.is_initialized", lambda: True)
    monkeypatch.setattr("relax.components.sft.attach_tq_client", MagicMock())

    args = _make_args(global_batch_size=2)
    args.sft_async_prepack = True
    args.eval_size = 0.2
    args.video_fps = 1.25
    args.video_fps_max_frames = 6
    args.video_max_token_num = 20
    SFTCls = SFT.func_or_class
    sft = SFTCls.__new__(SFTCls)
    sft.config = args
    sft.role = "sft"
    sft.step = 0
    sft._dataset = None
    sft._eval_dataset = None
    sft._eval_indices = None
    sft._batch_producers = []
    sft._train_size = 0
    sft._tokenizer = None
    sft._processor_pool = None
    sft._logger_instance = MagicMock()
    sft._runtime_env = None
    sft._init_remote_batch_producers = MagicMock(side_effect=lambda: setattr(sft, "_train_size", 8))

    sft._init_data_pipeline()

    train_indices, eval_indices = resolve_sft_split_indices(10, 0.2, seed=args.seed)
    assert sft._train_size == len(train_indices)
    assert sft._eval_indices == eval_indices
    fake_ds.restrict_training_indices.assert_not_called()
    assert [sample.source_idx for sample in sft._build_eval_batches()] == list(eval_indices)
    media_config = processor_pool.call_args.kwargs["multimodal_config"]
    assert (media_config.video_fps, media_config.video_fps_max_frames, media_config.video_max_token_num) == (
        1.25,
        6,
        20,
    )


@pytest.mark.parametrize("remote_pipeline", [False, True])
def test_sft_independent_eval_propagates_rank_image_preprocessing(monkeypatch, remote_pipeline):
    from relax.components.sft import SFT

    fake_ds, _ = _patch_pipeline_dependencies(monkeypatch)
    dataset_calls = []

    def make_dataset(**kwargs):
        dataset_calls.append(kwargs)
        return fake_ds

    monkeypatch.setattr("relax.components.sft.SFTStreamingDataset", make_dataset)
    args = _make_args(global_batch_size=2)
    args.eval_prompt_data = "/fake/eval.jsonl"
    args.multimodal_keys = {"image": "images"}
    args.sft_image_preprocess_on_rank = True
    args.sft_mask_reasoning = True
    args.sft_loss_last_turn_only = True
    args.sft_ignore_empty_think = True

    SFTCls = SFT.func_or_class
    sft = SFTCls.__new__(SFTCls)
    sft.config = args
    sft.role = "sft"
    sft.step = 0
    sft._dataset = None
    sft._eval_dataset = None
    sft._eval_indices = None
    sft._batch_producers = []
    sft._train_size = len(fake_ds)
    sft._tokenizer = None
    sft._processor_pool = None
    sft._logger_instance = MagicMock()
    sft._runtime_env = None

    if remote_pipeline:
        sft._init_remote_eval_pipeline()
    else:
        sft._should_use_remote_batch_producer = MagicMock(return_value=False)
        sft._init_data_pipeline()

    eval_kwargs = dataset_calls[-1]
    assert eval_kwargs["path"] == ["/fake/eval.jsonl"]
    assert eval_kwargs["image_preprocess_on_rank"] is True
    assert all(call["loss_mask_reasoning"] is True for call in dataset_calls)
    assert all(call["loss_last_turn_only"] is True for call in dataset_calls)
    assert all(call["loss_ignore_empty_think"] is True for call in dataset_calls)


@pytest.mark.asyncio
async def test_sft_remote_step_produces_eval_before_advancing_step(monkeypatch):
    from relax.components import sft as sft_module
    from relax.components.sft import SFT

    class _RemoteProduce:
        def __init__(self):
            self.calls = []

        def remote(self, step, partition_id, global_batch_size, force_multimodal_field):
            self.calls.append((step, partition_id, global_batch_size, force_multimodal_field))
            return object()

    class _RemoteProducer:
        def __init__(self):
            self.produce_partition = _RemoteProduce()

    monkeypatch.setenv("RELAX_SFT_TQ_SHARDS", "2")
    monkeypatch.setattr(
        sft_module,
        "_ray_get_many_async",
        AsyncMock(
            return_value=[
                {"crossed_epoch": False, "epoch": 0},
                {"crossed_epoch": False, "epoch": 0},
            ]
        ),
    )

    args = _make_args(global_batch_size=4)
    args.sft_async_prepack = True
    SFTCls = SFT.func_or_class
    sft = SFTCls.__new__(SFTCls)
    sft.config = args
    sft.role = "sft"
    sft.step = 0
    sft.data_system_client = MagicMock()
    sft._dataset = None
    sft._eval_dataset = MagicMock()
    sft._eval_indices = None
    sft._batch_producers = [_RemoteProducer(), _RemoteProducer()]
    sft._train_size = 8
    sft._tokenizer = None
    sft._processor_pool = None
    sft._logger_instance = MagicMock()
    sft._stop_event = MagicMock()
    sft._stop_event.is_set = MagicMock(return_value=False)

    async def _maybe_produce_eval(completed_steps):
        assert sft.step == 0
        assert completed_steps == 1

    sft._maybe_produce_eval = AsyncMock(side_effect=_maybe_produce_eval)

    await sft._produce_one_step()

    sft._maybe_produce_eval.assert_awaited_once()
    assert sft.step == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("returned_count", [0, 3])
async def test_sft_step_rejects_empty_or_partial_batch(monkeypatch, returned_count):
    from relax.components.sft import SFT

    fake_ds, _ = _patch_pipeline_dependencies(monkeypatch)
    fake_ds.get_batch_async = AsyncMock(return_value=([_make_processed(i) for i in range(returned_count)], False))

    fake_client = MagicMock()
    fake_client.async_put = AsyncMock(return_value=None)
    monkeypatch.setattr("relax.components.sft.attach_tq_client", lambda *a, **kw: fake_client)

    args = _make_args(global_batch_size=4)
    SFTCls = SFT.func_or_class
    sft = SFTCls.__new__(SFTCls)
    sft.config = args
    sft.role = "sft"
    sft._healthy = True
    sft.step = 0
    sft.data_system_client = fake_client
    sft._dataset = None
    sft._eval_dataset = None
    sft._eval_indices = None
    sft._train_size = 0
    sft._tokenizer = None
    sft._processor_pool = None
    sft._logger_instance = None
    sft._stop_event = MagicMock()
    sft._stop_event.is_set = MagicMock(return_value=False)
    sft._init_data_pipeline()

    with pytest.raises(RuntimeError, match=rf"dataset returned {returned_count}/4 samples"):
        await sft._produce_one_step()

    fake_client.async_put.assert_not_awaited()
    assert sft.step == 0


@pytest.mark.asyncio
async def test_sft_eval_rejects_source_with_no_valid_samples(monkeypatch):
    from relax.components.sft import SFT

    _patch_pipeline_dependencies(monkeypatch)
    fake_client = MagicMock()
    fake_client.async_put = AsyncMock(return_value=None)
    monkeypatch.setattr("relax.components.sft.attach_tq_client", lambda *a, **kw: fake_client)

    args = _make_args(global_batch_size=4)
    args.eval_interval = 1
    args.eval_prompt_data = "/fake/eval.jsonl"
    SFTCls = SFT.func_or_class
    sft = SFTCls.__new__(SFTCls)
    sft.config = args
    sft.role = "sft"
    sft._healthy = True
    sft.step = 0
    sft.data_system_client = fake_client
    sft._dataset = MagicMock()
    sft._eval_dataset = MagicMock()
    sft._eval_dataset.get_batch_in_order.return_value = []
    sft._eval_indices = None
    sft._logger_instance = None
    sft._stop_event = MagicMock()
    sft._stop_event.is_set = MagicMock(return_value=False)

    with pytest.raises(RuntimeError, match="source produced 0 valid samples"):
        await sft._maybe_produce_eval(completed_steps=1)

    fake_client.async_put.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("n_real", [1, 3, 4, 5, 8])
@pytest.mark.parametrize("image_preprocess_on_rank", [False, True])
async def test_classification_eval_pads_without_dropping_real_samples(n_real, image_preprocess_on_rank):
    from relax.components.sft import SFT

    samples = [
        ProcessedSample(
            tokens=torch.tensor([idx + 1, 99], dtype=torch.long),
            loss_mask=torch.ones(1, dtype=torch.long),
            total_length=2,
            multimodal_train_inputs=None,
            source_idx=idx,
            classification_label=torch.tensor(idx % 2, dtype=torch.long),
        )
        for idx in range(n_real)
    ]
    fake_client = MagicMock()
    fake_client.async_put = AsyncMock(return_value=None)

    SFTCls = SFT.func_or_class
    sft = SFTCls.__new__(SFTCls)
    sft.config = SimpleNamespace(
        loss_type="sft",
        eval_size=n_real,
        eval_interval=1,
        global_batch_size=4,
        task_type="seq_cls",
        sft_async_prepack=False,
        multimodal_keys={"image": "images"} if image_preprocess_on_rank else None,
        sft_image_preprocess_on_rank=image_preprocess_on_rank,
        sft_eval_chunk_drain_timeout_sec=1,
        eval_prompt_data=None,
        generation_task=None,
    )
    sft.step = 0
    sft.data_system_client = fake_client
    sft._logger_instance = MagicMock()
    sft._build_eval_batches = MagicMock(return_value=samples)
    sft._wait_for_partition_drained = AsyncMock(return_value=True)

    await sft._maybe_produce_eval(completed_steps=1)

    expected_chunks = (n_real + 3) // 4
    assert fake_client.async_put.await_count == expected_chunks
    weights = torch.cat([call.kwargs["data"]["sample_weights"] for call in fake_client.async_put.call_args_list])
    assert weights.tolist() == [1.0] * n_real + [0.0] * (expected_chunks * 4 - n_real)
    for call in fake_client.async_put.call_args_list:
        if image_preprocess_on_rank:
            assert list(call.kwargs["data"][SFT_IMAGE_REFS_FIELD]) == [None] * 4
        else:
            assert SFT_IMAGE_REFS_FIELD not in call.kwargs["data"]
    partition_ids = [call.kwargs["partition_id"] for call in fake_client.async_put.call_args_list]
    assert partition_ids == [f"sft_eval_1_n{expected_chunks}_{idx}" for idx in range(expected_chunks)]


@pytest.mark.asyncio
@pytest.mark.parametrize("loss_type", ["dpo", "rm"])
@pytest.mark.parametrize(("n_pairs", "dp_size"), [(1, 1), (2, 2), (6, 2), (10, 2)])
async def test_preference_eval_preserves_pairs_and_partial_batches(loss_type, n_pairs, dp_size):
    from relax.components.sft import SFT
    from relax.engine.sft.dataset.preference import ProcessedPreferencePair

    pairs = [
        ProcessedPreferencePair(
            pair_id=idx,
            chosen_tokens=torch.tensor([idx, 100]),
            rejected_tokens=torch.tensor([idx, 101]),
            chosen_loss_mask=torch.tensor([1]),
            rejected_loss_mask=torch.tensor([1]),
            chosen_total_length=2,
            rejected_total_length=2,
            chosen_prompt_length=1,
            rejected_prompt_length=1,
            chosen_completion_length=1,
            rejected_completion_length=1,
            source_idx=idx,
        )
        for idx in reversed(range(n_pairs))
    ]
    sft = SFT.func_or_class.__new__(SFT.func_or_class)
    sft.config = SimpleNamespace(
        loss_type=loss_type,
        eval_size=n_pairs,
        eval_interval=1,
        global_batch_size=4,
        data_parallel_size=dp_size,
        sft_async_prepack=False,
        multimodal_keys=None,
        eval_prompt_data=None,
        generation_task=None,
    )
    sft.step = 20
    sft.data_system_client = SimpleNamespace(async_put=AsyncMock(), eval_prompt_data=None, generation_task=None)
    sft._logger_instance = MagicMock()
    sft._build_eval_batches = MagicMock(return_value=pairs)
    sft._wait_for_partition_drained = AsyncMock(return_value=True)

    await sft._maybe_produce_eval(completed_steps=21)

    chunks = sft.data_system_client.async_put.call_args_list
    expected_sizes = [4] * (n_pairs // 4) + ([n_pairs % 4] if n_pairs % 4 else [])
    assert [len(call.kwargs["data"]["pair_ids"]) for call in chunks] == expected_sizes
    assert [call.kwargs["partition_id"] for call in chunks] == [
        f"sft_eval_21_n{len(chunks)}_p{n_pairs}_{idx}" for idx in range(len(chunks))
    ]
    chosen = [tokens.tolist() for call in chunks for tokens in call.kwargs["data"]["chosen_tokens"]]
    assert chosen == [pair.chosen_tokens.tolist() for pair in pairs]


@pytest.mark.asyncio
async def test_sft_loop_advances_step(monkeypatch):
    from relax.components.sft import SFT

    _patch_pipeline_dependencies(monkeypatch)

    fake_client = MagicMock()
    fake_client.async_put = AsyncMock(return_value=None)
    fake_client.async_get_partition_list = AsyncMock(return_value=[])
    monkeypatch.setattr("relax.components.sft.attach_tq_client", lambda *a, **kw: fake_client)

    args = _make_args(global_batch_size=2, num_rollout=3)
    SFTCls = SFT.func_or_class
    sft = SFTCls.__new__(SFTCls)
    sft.config = args
    sft.role = "sft"
    sft._healthy = True
    sft.step = 0
    sft.data_system_client = fake_client
    sft._dataset = None
    sft._eval_dataset = None
    sft._eval_indices = None
    sft._train_size = 0
    sft._tokenizer = None
    sft._processor_pool = None
    sft._logger_instance = None
    sft._stop_event = MagicMock()
    sft._stop_event.is_set = MagicMock(return_value=False)
    sft._init_data_pipeline()

    for _ in range(3):
        await sft._produce_one_step()
    assert sft.step == 3
    assert fake_client.async_put.await_count == 3
    seen_partitions = [c.kwargs.get("partition_id") for c in fake_client.async_put.call_args_list]
    assert seen_partitions == ["sft_0", "sft_1", "sft_2"]


@pytest.mark.asyncio
async def test_sft_resume_only_produces_remaining_steps():
    from relax.components.sft import SFT

    SFTCls = SFT.func_or_class
    sft = SFTCls.__new__(SFTCls)
    sft.config = _make_args(num_rollout=5)
    sft.step = 2
    sft._stop_event = MagicMock()
    sft._stop_event.is_set = MagicMock(return_value=False)

    async def _produce_one_step():
        sft.step += 1

    sft._produce_one_step = AsyncMock(side_effect=_produce_one_step)

    await sft._async_run()

    assert sft.step == 5
    assert sft._produce_one_step.await_count == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("start_step", [5, 6])
async def test_sft_resume_at_or_after_end_produces_nothing(start_step):
    from relax.components.sft import SFT

    SFTCls = SFT.func_or_class
    sft = SFTCls.__new__(SFTCls)
    sft.config = _make_args(num_rollout=5)
    sft.step = start_step
    sft._stop_event = MagicMock()
    sft._stop_event.is_set = MagicMock(return_value=False)
    sft._produce_one_step = AsyncMock()

    await sft._async_run()

    sft._produce_one_step.assert_not_awaited()


@pytest.mark.parametrize(
    "config_values",
    [
        {"model_type": "llama"},
        {"model_type": "custom_unregistered", "auto_map": {"AutoConfig": "custom.Config"}},
        {},
    ],
)
def test_pad_token_resolution_propagates_invalid_config_errors(monkeypatch, config_values):
    from relax.components import sft

    error = ValueError("invalid model configuration")

    def invalid_config(*args, **kwargs):
        raise error

    monkeypatch.setattr(sft.AutoConfig, "from_pretrained", invalid_config)
    monkeypatch.setattr(sft.PretrainedConfig, "get_config_dict", lambda *a, **kw: (config_values, {}))
    with pytest.raises(ValueError) as actual:
        sft._resolve_pad_token_ids_from_config("unused")
    assert actual.value is error


def test_pad_token_resolution_supports_unregistered_model_type(tmp_path):
    from relax.components.sft import _resolve_pad_token_ids_from_config

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "custom_model_not_registered_with_transformers",
                "image_token_id": 101,
                "video_token_id": 102,
                "audio_token_id": 103,
            }
        ),
        encoding="utf-8",
    )

    assert _resolve_pad_token_ids_from_config(str(tmp_path)) == frozenset({101, 102, 103})


def test_pad_token_resolution_keeps_registered_config_aliases(monkeypatch):
    from transformers.models.gemma3.configuration_gemma3 import Gemma3Config

    from relax.components import sft

    config = Gemma3Config()
    assert "image_token_id" not in config.to_dict()
    monkeypatch.setattr(sft.AutoConfig, "from_pretrained", lambda *args, **kwargs: config)

    assert sft._resolve_pad_token_ids_from_config("unused") == frozenset({262144})


@pytest.mark.asyncio
@pytest.mark.parametrize("n_real,pre_shifted", [(3, False), (5, True)])
async def test_causal_eval_keeps_every_real_sample_and_zero_masks_padding(n_real, pre_shifted):
    from relax.components.sft import SFT

    samples = [_make_processed(i) for i in range(n_real)]
    for sample in samples:
        sample.tokens = sample.tokens + sample.source_idx * 10
        if pre_shifted:
            sample.pre_shifted_labels = torch.where(sample.loss_mask.bool(), sample.tokens, -100)
    original_masks = [sample.loss_mask.clone() for sample in samples]
    sft = SFT.func_or_class.__new__(SFT.func_or_class)
    sft.config = SimpleNamespace(
        loss_type="sft",
        qwen38_sft_mok_packing=False,
        sft_async_prepack=False,
        eval_size=n_real,
        eval_interval=1,
        global_batch_size=4,
        task_type="causal_lm",
        multimodal_keys=None,
        eval_prompt_data=None,
        generation_task=None,
    )
    sft.step = 0
    sft._logger_instance = MagicMock()
    sft.data_system_client = MagicMock(async_put=AsyncMock())
    sft._build_eval_batches = MagicMock(return_value=samples)
    sft._wait_for_partition_drained = AsyncMock(return_value=True)
    await sft._maybe_produce_eval(1)
    chunks = [call.kwargs["data"] for call in sft.data_system_client.async_put.call_args_list]
    masks = [mask for chunk in chunks for mask in chunk["loss_masks"]]
    tokens = [row for chunk in chunks for row in chunk["tokens"]]
    assert all(len(chunk["tokens"]) == 4 for chunk in chunks)
    assert len(chunks) == (n_real + 3) // 4
    assert all(torch.equal(tokens[i], samples[i].tokens) for i in range(n_real))
    assert sum(int(mask.sum()) for mask in masks) == sum(int(mask.sum()) for mask in original_masks)
    assert all(not mask.any() for mask in masks[n_real:])
    assert all(torch.equal(sample.loss_mask, mask) for sample, mask in zip(samples, original_masks, strict=True))
    if pre_shifted:
        labels = [row for chunk in chunks for row in chunk["pre_shifted_labels"]]
        assert all(torch.all(row == -100) for row in labels[n_real:])
