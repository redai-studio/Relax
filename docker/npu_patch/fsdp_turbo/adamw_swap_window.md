# Bound pending AdamWSwap device-to-host copies

This optional patch targets the [FSDPTurbo source checkout at 68754b2](https://gitcode.com/Ascend/FSDPTurbo/tree/68754b2259ffab2364120bf496bb11bce37c9866). It does not change the Docker image pin. From the Relax root, set `TURBO_ROOT` to the checkout used by every worker and run the following commands once.

```bash
patch="$PWD/docker/npu_patch/fsdp_turbo/adamw_swap_window.patch"
git -C "$TURBO_ROOT" apply --check "$patch"
git -C "$TURBO_ROOT" apply "$patch"
PYTHONPATH="$TURBO_ROOT:${PYTHONPATH:-}" python -m pytest -q docker/npu_patch/fsdp_turbo/test_adamw_swap_window.py
```

Set `FSDP_TURBO_D2H_WINDOW=2` in the training actors' environment to test a window of two state-copy batches. With Ray, include the key in the existing `--train-env-vars` JSON. Unset the variable or set it to zero to use the original schedule. Negative limits are invalid. Remote storage backends bypass the window.

The local AdamWSwap path records an event after each nonempty batch of asynchronous state copies. When the window fills, the host waits for the oldest event. The tail carries over to the next step. This bounds the number of copies retaining device storage while keeping the existing H2D prefetch and step completion events. A window of one serializes these copies. Compare peak reserved memory, allocator retries and step time with the same batches before selecting a limit.
