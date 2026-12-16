# Model-agnostic Agentic dispatch

Keep `relax/agentic/**` and every external agent harness or toolchain free of model-specific branches, template quirks, SGLang processor workarounds, and runtime monkey-patches. Model-specific behavior lives inside Relax under the `model_assets` registry (`relax/utils/model_assets.py`) and is dispatched automatically from the checkpoint's Hugging Face `config.json` `model_type`.

## Ownership boundaries

| Layer / path | Owns | Must NOT contain |
| --- | --- | --- |
| `relax/models/<model>/assets.py` | Lightweight registry descriptor keyed by `MODEL_TYPES` (pointers to adapters and optional advisory defaults) | Heavy imports (Megatron, SGLang, CUDA, model weights) or runtime logic |
| `relax/utils/data/<model>.py` | Model-specific chat-template, boundary, token-response, and visible-content span hooks referenced by `AGENTIC_CHAT_TEMPLATE` | Agent loop, reward/backfill policy, or harness-specific logic |
| `relax/utils/data/processing_utils.py` | Encoding helpers shared across single-turn rollout, `ProcessorPool`, and `SGLangMessageCompiler` (`extract_processor_input_ids`, `encode_rollout_prompt`, `order_tool_result_messages`) | Harness policy or backend engine lifecycle |
| `relax/backends/sglang/<model>/` | Model-specific SGLang launch adapter (`SGLANG_LAUNCH_ADAPTER`) and isolated `processors/` subpackage for external multimodal processors | Imports from Megatron or training-runtime modules inside `processors/` |
| `relax/backends/megatron/` (and `relax/models/<model>/`) | Training-backend hooks (for example workspace caps, checkpointing, bridge/converter logic) | Agentic session or harness branching |
| `relax/agentic/**` | Protocol ingress, `SessionForest`, Group/Session lifecycle, generic hook dispatch, and export | Model-name conditionals (`if model_type == ...`), model-specific special tokens, or harness-specific adapters |
| External agent harness / recipe / toolchain | Task lifecycle, `--agent-command`, tool/sandbox cleanup, exit/retry/backfill policy, reward/advantage logic, and normal CLI flags | Per-model adapter modules, AST/runtime monkey-patches of `relax/agentic/**`, or hardcoded token-ID parsing for model tags |

## Discovery mechanism

`relax.utils.model_assets` discovers `relax/models/*/assets.py` via `importlib.util.spec_from_file_location` without importing `relax/models/<model>/__init__.py` or training bridges:

- `get_model_assets(model_type)` returns the matching `assets.py` module whose `MODEL_TYPES` tuple contains `model_type`, or `None`.
- `get_local_model_assets(model_path)` reads `<model_path>/config.json` and returns `(get_model_assets(config.get("model_type")), config)`.
- `SGLangMessageCompiler` resolves `assets` once from `tokenizer.name_or_path` and binds `AGENTIC_CHAT_TEMPLATE` and optional `AGENTIC_TOOL_PARSER`.
- `relax.backends.sglang.model_launch_adapters(*checkpoints, hook=...)` resolves `SGLANG_LAUNCH_ADAPTER` for the supplied checkpoints (or across all registered assets when called without checkpoints for environment cleanup).

Keep `assets.py` fast and safe to import in CPU-only launcher and test processes.

## `assets.py` attribute contract

| Attribute | Required | Value | Consumer |
| --- | --- | --- | --- |
| `MODEL_TYPES` | Yes | `tuple[str, ...]` matching HF `config.json["model_type"]` (for example `("kimi_k3", "kimi_k31")`) | `relax.utils.model_assets` |
| `AGENTIC_CHAT_TEMPLATE` | No | Module (typically `relax.utils.data.<model>`) implementing one or more optional hooks below | `SGLangMessageCompiler`, `AgenticSessionShard` |
| `AGENTIC_TOOL_PARSER` | No | `(model_dir, module_name)` tuple loaded via `load_model_assets(*tool_parser)` when a model needs a custom tool-parser helper | `SGLangMessageCompiler`, `_decode_response_payload` |
| `SGLANG_LAUNCH_ADAPTER` | No | Dotted module path (for example `"relax.backends.sglang.glm53_flash.launch"`) | `relax.backends.sglang.model_launch_adapters` |
| `AGENTIC_DEFAULT_CHAT_TEMPLATE_KWARGS` | No | `dict[str, Any]` advisory default template kwargs for launchers/recipes | Optional launcher metadata (does not alter `relax/utils/arguments.py` defaults or override explicit flags) |
| `AGENTIC_DEFAULT_REASONING_PARSER` | No | `str` advisory default `--agentic-reasoning-parser` name | Optional launcher metadata (same caveat as above) |
| `AGENTIC_DEFAULT_TOOL_CALL_PARSER` | No | `str` advisory default `--agentic-tool-call-parser` name | Optional launcher metadata (same caveat as above) |

Minimal `relax/models/<model>/assets.py` skeleton:

```python
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from relax.utils.data import my_model


MODEL_TYPES = ("my_model",)
AGENTIC_CHAT_TEMPLATE = my_model
SGLANG_LAUNCH_ADAPTER = "relax.backends.sglang.my_model.launch"
AGENTIC_DEFAULT_CHAT_TEMPLATE_KWARGS = {"thinking": True}
AGENTIC_DEFAULT_REASONING_PARSER = "my_reasoning_parser"
AGENTIC_DEFAULT_TOOL_CALL_PARSER = "my_tool_parser"
```

## Optional `AGENTIC_CHAT_TEMPLATE` hooks

Every hook on `AGENTIC_CHAT_TEMPLATE` is optional and resolved via `getattr` / `hasattr` in `relax/agentic/**`. Implement only the hooks a model actually needs:

| Hook | Signature / type | Call site | Contract |
| --- | --- | --- | --- |
| `render_agentic_prompt` | `(render, tokenizer, messages, context, previous_message, previous_token, *, chat_template=None) -> tuple[str, str, str \| None]` | `relax/agentic/pipeline/chat_template.py::render_prompt` | Customize initial-prompt or incremental observation rendering (for example injecting a minimal assistant stub for a leading `tool` delta or preserving a missing turn terminator on truncated output). Return `(prompt_text, calibration_prefix, generation_prompt)`. |
| `order_messages` | `(messages, previous_message=None) -> list[dict[str, Any]]` | `SGLangMessageCompiler._encode` and `AgenticSessionShard._build_sample` | Return a new list without mutating `messages` (typically wrapping `order_tool_result_messages`). `previous_message` must default to `None` because `_build_sample` passes the full message list to keep `sample.multimodal_inputs` aligned. |
| `trim_observation_boundary` | `(tokenizer, previous_token, train_prompt_ids, backend_prompt_ids) -> tuple[list[int], list[int]]` | `SGLangMessageCompiler._encode` (only when `observation=True` and `previous_token is not None`) | Drop or reconcile duplicate boundary tokens between the previously committed assistant token and the newly encoded observation in both train and backend token IDs. |
| `response_token_ids` | `(tokenizer, token_ids) -> list[int]` | `relax/agentic/session/service.py::_decode_response_payload` | Strip or normalize trailing stop/control tokens before decoding a committed assistant turn for reasoning/tool-call parsing. |
| `FORCE_REASONING` | `bool` (default `False`) | `relax/agentic/session/service.py::_decode_response_payload` | Legacy fallback only: when SGLang's `ReasoningParser.for_generation` is unavailable, pass `force_reasoning=True` to `ReasoningParser(...)`. Ignored when `for_generation` exists. |
| `visible_content_token_spans` | `(tokenizer, token_ids, *, chat_template_kwargs=None, generation_prompt=None) -> Sequence[tuple[int, int]] \| None` | `AgenticSessionShard` on response commit | Return half-open `[start, end)` token spans (relative to that turn's `token_delta`) covering visible non-reasoning assistant content, honoring prefilled reasoning openers/closers in `generation_prompt` (or mode flags in `chat_template_kwargs` when `generation_prompt` is absent). Relax writes `[int(start), int(end)]` pairs to `agentic_trace.turns[i]["visible_content_token_spans"]`. Return `None` when a minimal stub tokenizer lacks the lookup method (such as `convert_tokens_to_ids` or `get_added_vocab`), and raise `ValueError` when a real tokenizer omits required control tokens. |

## `SGLANG_LAUNCH_ADAPTER` contract

When a model needs SGLang engine environment variables, extra config fields, or an external multimodal processor without modifying Docker SGLang patches, place the adapter under `relax/backends/sglang/<model>/launch.py` (modeled on `relax/backends/sglang/deepseekv41/launch.py` and `relax/backends/sglang/glm53_flash/launch.py`):

- Define `POLICY_ENV_VARS: tuple[str, ...]` and `MODEL_CONFIG_FIELDS: tuple[str, ...]` (empty tuples when unused).
- Implement `configure_policy(args, kwargs) -> None` to apply policy-engine settings. Respect explicit user overrides (for example check `args.sglang_external_model_package` and an already-set `SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE` before setting your package).
- Implement `clear_policy_settings(args, env, *, keep_model_package: bool) -> None` to remove only your adapter's own environment values when spawning auxiliary engines (such as a judge/RM engine for a different model), preserving user overrides.
- Place any external SGLang multimodal processor inside a dedicated subpackage (for example `relax/backends/sglang/<model>/processors/`) with an empty `__init__.py` that does not import Megatron or training-runtime modules, because SGLang imports that package inside its worker process.

## Shared rollout and Agentic encoding boundary

Single-turn rollout (`relax/engine/rollout/sglang_rollout.py`), `ProcessorPool` (`relax/utils/data/processor_pool.py`), and `SGLangMessageCompiler` (`relax/agentic/pipeline/runtime.py`) share `extract_processor_input_ids`, `encode_rollout_prompt`, and `order_tool_result_messages` from `relax/utils/data/processing_utils.py`. Keep `extract_processor_input_ids` converting 1D `torch.Tensor` outputs from processors that force `return_tensors="pt"` into plain `list[int]`.

`encode_rollout_prompt` currently centralizes rollout prompt-placeholder encoding inside `processing_utils.py` (outside `relax/agentic/**`). If an additional model family needs distinct rollout-engine placeholder encoding, extract that dispatch behind a `model_assets` / `AGENTIC_CHAT_TEMPLATE` hook instead of expanding conditional chains.

## How external agent harnesses should integrate

External harnesses and launch toolchains should stay model-agnostic:

1. **Resolve defaults without hardcoding model maps**: Optionally call `relax.utils.model_assets.get_local_model_assets(model_path)` at launch time to read `AGENTIC_DEFAULT_CHAT_TEMPLATE_KWARGS`, `AGENTIC_DEFAULT_REASONING_PARSER`, and `AGENTIC_DEFAULT_TOOL_CALL_PARSER` as fallbacks, while always letting explicit user flags win and verifying parser names exist in the installed SGLang version.
2. **Pass standard CLI flags**: Configure `--hf-checkpoint`, `--apply-chat-template-kwargs`, `--agentic-reasoning-parser`, and `--agentic-tool-call-parser` directly; do not copy model-specific flags or SGLang processor env vars across unrelated model recipes.
3. **Send canonical complete history**: Use `/v1/chat/completions`, `/v1/responses`, or `/v1/messages` with standard `messages`, `tools`, and `chat_template_kwargs`. Do not rewrite model-specific control tokens or replicate `SGLangMessageCompiler` encoding in the harness.
4. **Consume exported spans for token-level credit**: When a custom loss or converter weights only visible assistant text, read `agentic_trace.turns[i]["visible_content_token_spans"]` from the exported sample instead of maintaining per-model token-tag scanners. Keep any task-specific explicit override (or fallback when `visible_content_token_spans` is absent) clearly scoped to the harness.
5. **Keep policy in the harness, never patch Relax**: Exit codes, retry/backfill rules, media/sandbox lifecycle, and reward computation belong in the harness. Never monkey-patch `relax/agentic/**` (for example AST-rewriting `service.py` or swapping `SGLangMessageCompiler`) and never add model-specific training hooks in a harness when the fix belongs in `relax/models/<model>/` or `relax/backends/`.

## Verification checklist for new model adapters

1. Add focused CPU behavioral tests (for example under `tests/cpu/agentic/` or `tests/cpu/utils/data/`) covering `get_model_assets` / `get_local_model_assets` lookup, each added hook, edge cases (such as malformed JSON tool arguments, truncated turns, minimal stub tokenizers returning `None`, and real tokenizers missing control tokens raising `ValueError`), and `SGLANG_LAUNCH_ADAPTER` configure/clear behavior.
2. Guard only genuinely unavailable upstream `transformers` / `sglang` model imports with `pytest.importorskip`; do not mock away the contract being tested.
3. Confirm `relax/agentic/` contains no new references to the model name or `model_type`.

Source anchors: `relax/utils/model_assets.py`, `relax/utils/data/processing_utils.py`, `relax/agentic/pipeline/chat_template.py`, `relax/agentic/pipeline/runtime.py`, `relax/agentic/session/service.py`, `relax/agentic/session/state.py`, `relax/backends/sglang/__init__.py`, `relax/models/kimi_k3/assets.py`, `relax/models/glm53_flash/assets.py`, `relax/backends/sglang/glm53_flash/launch.py`, and `tests/cpu/agentic/test_model_asset_dispatch.py`.
