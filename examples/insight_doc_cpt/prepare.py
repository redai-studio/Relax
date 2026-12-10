# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Prepare a pinned InSight-doc shard and verify Qwen4 multimodal CPT on
CPU."""

import argparse
import io
import json
import re
from pathlib import Path
from typing import Any, Callable

from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)
DATASET = "m-Just/InSight-doc-SFT-18k"
REVISION = "18fe1e79c0d1e66dc0a5c29ba8da50cea3308f7f"
SHARD = "data/train-000000.parquet"
IMAGE_MAX_TOKENS = 256
SEQ_LENGTH = 16384
ROLES = ("system", "tools", "user", "assistant", "tool_call", "tool_response")
CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def prepare(output: Path) -> tuple[list[dict], int]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from PIL import Image

    source = hf_hub_download(DATASET, SHARD, repo_type="dataset", revision=REVISION, local_dir=output / "source")
    parquet = pq.ParquetFile(source)
    records = []
    for batch in parquet.iter_batches(batch_size=1):
        row = batch.to_pylist()[0]
        if not row["num_tool_calls"]:
            continue
        messages = []
        for message in row["messages"]:
            message = dict(message)
            if message["role"] == "assistant":
                # Preserve text/call order. Relax merges each call into the preceding assistant turn.
                parts = CALL.split(message["content"])
                for i, part in enumerate(parts):
                    if i % 2:
                        messages.append({"role": "tool_call", "content": json.dumps(json.loads(part))})
                    elif part.strip():
                        messages.append({"role": "assistant", "content": part.strip()})
            else:
                messages.append(message)
        image_dir = output / "images" / row["id"]
        image_dir.mkdir(parents=True, exist_ok=True)
        paths = []
        for i, image in enumerate(row["images"]):
            data = image["bytes"]
            with Image.open(io.BytesIO(data)) as decoded:
                suffix = decoded.format.lower()
            path = image_dir / f"{i}.{suffix}"
            path.write_bytes(data)
            paths.append(str(path))
        records.append(
            {
                "messages": messages,
                "tools": row["tools"],
                "images": paths,
                "metadata": {"source_id": row["id"], "data_source": row["data_source"]},
            }
        )
    write_jsonl(output / "train.jsonl", records)
    return records, parquet.metadata.num_rows


def write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def reference_input(record: dict, tokenizer: Any, processor: Any, media_config: Any) -> dict[str, Any]:
    """Use the checkpoint encoder directly, bypassing Relax's CPT
    mask/normalization."""
    from relax.utils.data.qwen4 import qwen4_chat_encoder
    from relax.utils.multimodal.image_utils import fetch_image

    image_paths = iter(record["images"])
    messages = []
    for raw in record["messages"]:
        if raw["role"] == "tool_call":
            call = json.loads(raw["content"])
            messages[-1].setdefault("tool_calls", []).append({"type": "function", "function": call})
            continue
        message = dict(raw)
        if "<image>" in message["content"]:
            parts = message["content"].split("<image>")
            content = []
            for i, part in enumerate(parts):
                if part:
                    content.append({"type": "text", "text": part})
                if i < len(parts) - 1:
                    content.append({"type": "image", "image": next(image_paths)})
            message["content"] = content
        messages.append(message)
    encoder = qwen4_chat_encoder(tokenizer)(tokenizer)
    ids, _ = encoder.to_tokens_and_labels(encoder.encode(messages, tools=record["tools"], preserve_thinking=True))
    images = [
        fetch_image({"image": path}, image_patch_size=processor.image_processor.patch_size, config=media_config)
        for path in record["images"]
    ]
    try:
        return processor(input_ids=ids, images=images, return_tensors="pt", return_mm_token_type_ids=False)
    finally:
        for image in images:
            image.close()


def verify_masks(
    record: dict,
    make_dataset: Callable[[dict[str, int] | None], Any],
    tokenizer: Any,
    expected: dict[str, Any],
    output: Path,
) -> dict:
    """Check all switches on a real user-image -> call -> tool-image -> answer
    trajectory."""
    import torch

    from relax.utils.sft_utils import align_loss_mask_for_sft

    ids = expected["input_ids"][0]
    decoded, offsets = tokenizer.model.decode_with_offsets(ids.tolist())
    probes = []
    image_roles = []
    for message in record["messages"]:
        role = {"tool": "tool_response"}.get(message["role"], message["role"])
        if role == "tool_call":
            call = json.loads(message["content"])
            probes.append((role, f"<function={call['name']}>\n"))
        else:
            probes.extend((role, text.strip()) for text in message["content"].split("<image>") if text.strip())
            image_roles.extend([role] * message["content"].count("<image>"))
    description = record["tools"][0]["function"]["description"]
    assert decoded.count(description) == 1, "Tool schema must be injected exactly once"
    probes.append(("tools", description))
    positions = []
    for role, text in probes:
        matches = list(re.finditer(re.escape(text), decoded))
        assert matches, (role, text)
        indices = [i for match in matches for i, offset in enumerate(offsets) if match.start() <= offset < match.end()]
        assert indices, role
        positions.append((role, indices))
    start_id, end_id = [tokenizer.convert_tokens_to_ids(t) for t in ("<|vision_start|>", "<|vision_end|>")]
    starts = (ids == start_id).nonzero().flatten().tolist()
    ends = (ids == end_id).nonzero().flatten().tolist()
    assert len(starts) == len(ends) == len(image_roles)
    assert {role for role, _ in positions} == set(ROLES)
    all_on = dict.fromkeys((*ROLES, "image"), 1)
    cases = {"default": None, "empty": {}, "all_on": all_on}
    cases.update({f"{role}_off": {**all_on, role: 0} for role in (*ROLES, "image")})
    cases["all_off"] = dict.fromkeys(all_on, 0)
    visual = torch.zeros_like(ids, dtype=torch.bool)
    for start, end in zip(starts, ends, strict=True):
        visual[start : end + 1] = True
    counts = {}
    role_coverage = torch.zeros_like(ids)
    for name, config in cases.items():
        sample = make_dataset(config)._process_one(0)
        assert torch.equal(sample.tokens, ids), f"{name}: masks changed the input"
        assert torch.equal(sample.multimodal_train_inputs["image_grid_thw"], expected["image_grid_thw"])
        gates = {**dict.fromkeys(ROLES, 1), "image": 0, **(config or {})}
        for role, indices in positions:
            assert sample.loss_mask[indices].eq(gates[role]).all(), (name, role)
        for start, end, role in zip(starts, ends, image_roles, strict=True):
            assert sample.loss_mask[start : end + 1].eq(gates[role] * gates["image"]).all(), (name, role)
        if name in ("default", "empty", "image_off"):
            assert torch.equal(sample.loss_mask.bool(), ~visual)
        if name == "all_on":
            assert sample.loss_mask.eq(1).all()
        if name == "all_off":
            assert sample.loss_mask.eq(0).all()
        if name in {f"{role}_off" for role in ROLES}:
            role_coverage += 1 - sample.loss_mask
        shifted = align_loss_mask_for_sft(sample.loss_mask)
        assert torch.equal(shifted[:-1], sample.loss_mask[1:]) and shifted[-1] == 0
        counts[name] = {"supervised_targets": int(shifted.sum()), "tokens": len(ids)}
    assert role_coverage.eq(1).all(), "Text roles must partition the entire input, including images"
    (output / "sample.txt").write_text(decoded)
    return {"source_id": record["metadata"]["source_id"], "cases": counts}


def verify(model: str, output: Path, records: list[dict]) -> dict:
    import torch

    from relax.engine.sft.dataset.streaming import SFTStreamingDataset
    from relax.utils.data.processing_utils import load_processor, load_tokenizer
    from relax.utils.data.processor_pool import ProcessorPool
    from relax.utils.multimodal.config import MultimodalConfig

    torch.set_num_threads(1)
    tokenizer = load_tokenizer(model, trust_remote_code=True)
    processor = load_processor(model, trust_remote_code=True)
    media_config = MultimodalConfig(image_max_token_num=IMAGE_MAX_TOKENS)
    pool = ProcessorPool(model, pool_size=1, multimodal_config=media_config)

    def make_dataset(mask: dict[str, int] | None) -> SFTStreamingDataset:
        return SFTStreamingDataset(
            str(output / "train.jsonl"),
            tokenizer=tokenizer,
            processor_pool=pool,
            prompt_key="messages",
            tool_key="tools",
            multimodal_keys={"image": "images"},
            training_mode="cpt",
            cpt_template="multimodal",
            cpt_loss_mask=mask,
            apply_chat_template_kwargs={"preserve_thinking": True},
            prefetch_max_cached=0,
        )

    try:
        dataset = make_dataset({"image": 1})
        pad_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
        merge_size = processor.image_processor.merge_size
        lengths = []
        accepted = []
        for i, record in enumerate(records):
            sample = dataset._process_one(i)
            grid = sample.multimodal_train_inputs["image_grid_thw"]
            assert len(grid) == len(record["images"])
            assert int((sample.tokens == pad_id).sum()) == int((grid.prod(dim=1) // merge_size**2).sum())
            assert sample.loss_mask.eq(1).all()
            length = len(sample.tokens)
            lengths.append(
                {
                    "id": record["metadata"]["source_id"],
                    "images": len(grid),
                    "tokens": length,
                    "kept": length <= SEQ_LENGTH,
                }
            )
            if length <= SEQ_LENGTH:
                accepted.append(record)
            logger.info(f"Expanded {i + 1}/{len(records)} trajectories: {length} tokens")
        expected = reference_input(records[0], tokenizer, processor, media_config)
        masks = verify_masks(records[0], make_dataset, tokenizer, expected, output)
    finally:
        pool.shutdown()
    # Keep complete trajectories only; never truncate across image/tool boundaries.
    write_jsonl(output / "train.jsonl", accepted)
    return {"prepared": len(records), "kept": len(accepted), "lengths": lengths, "mask_check": masks}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Qwen4 checkpoint with its native tokenizer/processor")
    parser.add_argument("--output", type=Path, default=Path("outputs/insight-doc-cpt"))
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").unlink(missing_ok=True)
    records, source_rows = prepare(output)
    report = {
        "dataset": DATASET,
        "revision": REVISION,
        "shard": SHARD,
        "source_rows": source_rows,
        "model": args.model,
        "image_max_token_num": IMAGE_MAX_TOKENS,
        "seq_length": SEQ_LENGTH,
        **verify(args.model, output, records),
        "status": "PASS",
    }
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    logger.info(
        f"PASS: {report['kept']} complete trajectories; all role/image gates verified. Report: {output / 'report.json'}"
    )


if __name__ == "__main__":
    main()
