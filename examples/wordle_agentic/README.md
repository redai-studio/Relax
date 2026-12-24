# Wordle with Agentic GRPO

Train a model to guess a five-letter word in at most six turns. The [agent](agent.py) runs the game and computes the reward using the Python standard library. It includes 96 targets and needs no dataset download, sandbox or judge service.

## Origin and scope

The [OpenEnv Wordle tutorial](https://github.com/openenv/OpenEnv/blob/main/docs/source/tutorials/wordle-grpo.md) inspired the task. This example implements the rules locally under the [Relax license](../../LICENSE) (Apache-2.0). It includes no OpenEnv or TextArena source code, game assets or official dictionary.

The 96 words are a small smoke test for tool use. Repeated guesses and any five ASCII letters are allowed, even if they do not form a word. Each valid guess uses one attempt. There is no dictionary lookup, partial credit or speed bonus. Use separate, disjoint target sets to evaluate generalization.

## How a game works

Each target stays in session metadata. The model sees the same initial prompt and a single tool, `guess(word)`. The agent accepts any five ASCII letters, ignoring case. It marks exact matches (`G`) first, then uses remaining letter counts for misplaced matches (`Y`). All other positions get `X`.

For example, with the target `apple`, guessing `allee` returns `GYXXG`. The agent appends the full assistant message and the matching tool result to the history. The next guess can use that feedback. Only model-generated tokens contribute to the policy loss.

An exact guess earns 1 (`solved`). Six misses (`out_of_guesses`), an invalid call (`invalid_call`), a truncated response (`truncated`) or exhausting the generation budget before solving the puzzle (`out_of_tokens`) earns 0. The agent returns the guesses and feedback in `metadata.wordle` and the terminal reason in `metadata.outcome`. Transport errors fail the session without writing a game score.

## Run Qwen4 on two nodes

Use the same patched runtime and Qwen4-35B-A3B checkpoint as the [Qwen4 text recipe](../models/qwen4/README.md). Start from the Relax root on the head node of a running Ray cluster with exactly two GPU workers, each with eight H800 GPUs. The launcher places one session shard on each worker. The checkout, checkpoint and output directory must be accessible at the same absolute paths on both nodes.

```bash
export MODEL_DIR=/path/to/Qwen4-35B-A3B
export SAVE_DIR=/path/to/new/wordle-run
bash examples/wordle_agentic/run-qwen4-16xh800.sh
```

Set `DRY_RUN=1` to print the training command without writing data or connecting to Ray. The launcher uses `RAY_ADDRESS=auto` by default. It writes the puzzles to `$SAVE_DIR/wordle.jsonl` and the session traces to `$SAVE_DIR/agentic-obs/`. Inspect the tool calls, feedback and terminal rewards there. To preview the data separately, run `python3 examples/wordle_agentic/agent.py --prepare`.

To supply your own targets, set `WORDLE_WORDS_FILE` to an absolute path before launching. Use a UTF-8 file with one unique five-letter ASCII word per line. Case is ignored. This replaces only the hidden targets. It does not restrict the model's guesses.

The default run performs three GRPO updates. Each batch has 16 targets and eight games per target (global batch 128). Set `NUM_ROLLOUT=6` for one pass over all 96 targets. Each game shares 4,096 generated tokens across its turns within a 6,144-token context. The 16 GPUs alternate between training (TP2, PP2, CP1, EP8) and four TP4 rollout engines.

For another model, reuse the agent and dataset mapping with its own training recipe and matching reasoning and tool parsers. See the [Agentic rollout guide](../../docs/en/guide/agentic-rollout.md).

## Check the agent on CPU

Run `pytest tests/cpu/examples/test_wordle_agentic.py` from the repository root. The session tests launch the agent against a local stand-in for Chat Completions. They check the second request, the tool call ID, the remaining budget, reward delivery and service failure handling. They do not run Ray, a model or an optimizer.
