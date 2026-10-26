# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Long-lived SGLang HTTP server with the DSpark capture hook installed.

Split from the client (`capture/client.py`) on purpose: the model must outlive the
thing that drives it. An in-process `sglang.Engine` ties the scheduler
subprocesses' lifetime to the driver, and on this cluster the driver gets
SIGKILLed by the surrounding sandbox mid-run (observed repeatedly:
`memory.failcnt == 0` and a 463 GiB peak against a 2362 GiB cgroup limit rule
out a container OOM, and the schedulers themselves kept running as orphans).
A server process, by contrast, survives being orphaned — the first DSv4 server
launched this way stayed healthy for over an hour after its parent died.

So: start this once, then run `capture/client.py` against it as many times as needed;
a client crash costs one sample, not a 167 GB reload.

Launch with a shared staging directory outside the feature store:

    CUDA_HOME=/usr/local/cuda-12.9 python -m examples.specforge.capture.server \\
      --model-path <DSv4-Flash-0731 dir> --capture-dir <features>_inflight \\
      --aux-layer-ids 40,41,42 --tp-size 8 --max-length 131072 --prefill-tokens 32768
"""

import argparse
import os

from examples.specforge.capture.config import DEFAULT_PREFILL_TOKENS, capture_engine_options
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SGLang capture server for DSpark offline features.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--capture-dir", required=True, help="where the hook writes inflight tensors")
    parser.add_argument("--aux-layer-ids", help="comma-separated, must equal dflash_config.target_layer_ids")
    parser.add_argument(
        "--draft-model-config", help="Required for Qwen DFlash; derives capture layers and target checks"
    )
    parser.add_argument("--tp-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--prefill-tokens", type=int, default=DEFAULT_PREFILL_TOKENS)
    parser.add_argument("--max-running-requests", type=int, default=8)
    parser.add_argument("--mem-fraction-static", type=float, default=0.85)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=31000)
    args = parser.parse_args()
    args.capture_algorithm = "dspark"
    args.capture_model_type = "deepseek_v4"
    if args.draft_model_config:
        from transformers import AutoConfig

        from examples.specforge.common.draft_config import load_draft_config, validate_dflash_target

        draft = load_draft_config(args.draft_model_config)
        layers = draft["dflash_config"]["target_layer_ids"]
        if args.aux_layer_ids is not None and [int(i) for i in args.aux_layer_ids.split(",")] != layers:
            parser.error("--aux-layer-ids differs from the draft config")
        args.aux_layer_ids = ",".join(map(str, layers))
        if draft["architectures"] == ["DFlashDraftModel"]:
            target = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
            validate_dflash_target(draft, target.to_dict())
            args.capture_algorithm = "dflash"
            args.capture_model_type = target.model_type
    if not args.aux_layer_ids:
        parser.error("provide --draft-model-config or --aux-layer-ids")
    capture_engine_options(
        args.max_length, args.max_running_requests, args.prefill_tokens, algorithm=args.capture_algorithm
    )
    return args


def main() -> None:
    args = parse_args()

    # Read by the hook inside each scheduler subprocess.
    os.environ["RELAX_DSPARK_CAPTURE_DIR"] = args.capture_dir
    os.environ["RELAX_DSPARK_CAPTURE_LAYER_IDS"] = args.aux_layer_ids
    os.environ["RELAX_SPECFORGE_CAPTURE_MODEL_TYPE"] = args.capture_model_type
    os.makedirs(args.capture_dir, exist_ok=True)

    from sglang.srt.entrypoints.http_server import launch_server
    from sglang.srt.server_args import ServerArgs

    from examples.specforge.capture.patch import run_scheduler_process_with_capture

    server_args = ServerArgs(
        model_path=args.model_path,
        tp_size=args.tp_size,
        trust_remote_code=True,
        mem_fraction_static=args.mem_fraction_static,
        **capture_engine_options(
            args.max_length, args.max_running_requests, args.prefill_tokens, algorithm=args.capture_algorithm
        ),
        **({"moe_runner_backend": "marlin"} if args.capture_algorithm == "dspark" else {}),
        watchdog_timeout=3600,
        host=args.host,
        port=args.port,
    )
    logger.info(
        f"launching capture server on {args.host}:{args.port} "
        f"(tp={args.tp_size}, chunked_prefill_size={args.prefill_tokens}, capture_dir={args.capture_dir})"
    )
    launch_server(server_args, run_scheduler_process_func=run_scheduler_process_with_capture)


if __name__ == "__main__":
    main()
