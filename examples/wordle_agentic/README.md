# Wordle with Agentic GRPO

The [agent](agent.py) runs [TextArena](https://github.com/TextArena/TextArena) (`Wordle-v0`, [MIT](https://github.com/TextArena/TextArena/blob/main/LICENSE)) in each Relax session. It uses the reward formulas from the [OpenEnv Wordle GRPO example](https://github.com/openenv/OpenEnv/blob/049da18e34a924cd2a6c1b5a079c4221a087e2b3/examples/wordle/grpo.py#L46-L61) ([BSD-3-Clause](https://github.com/openenv/OpenEnv/blob/049da18e34a924cd2a6c1b5a079c4221a087e2b3/LICENSE)). The Relax adapter uses the [repository license](../../LICENSE). No OpenEnv server, judge model or external game service is required.

## Run Qwen4 on two nodes

Use the patched Relax runtime and Qwen4-35B-A3B checkpoint from the [Qwen4 text recipe](../models/qwen4/README.md). Start on the head of an existing Ray cluster with two workers of eight H800s each. Both workers need the checkout, checkpoint, output directory, agent interpreter and NLTK resources at the same absolute paths.

Install the example dependencies separately from the training environment. For example, on a shared filesystem with network access:

```bash
export WORDLE_PYTHON=/shared/wordle/venv/bin/python
export NLTK_DATA=/shared/wordle/nltk_data
python3 -m venv /shared/wordle/venv
"$WORDLE_PYTHON" -m pip install textarena==0.7.4 nltk==3.10.4
"$WORDLE_PYTHON" -m nltk.downloader -d "$NLTK_DATA" words averaged_perceptron_tagger_eng
```

For offline workers, stage these resources in advance. The agent checks the local data during startup and resolves TextArena's download request locally. `WORDLE_PYTHON` defaults to `python3`. Only the puzzle generator and the agent use this interpreter.

From the Relax root:

```bash
export MODEL_DIR=/path/to/Qwen4-35B-A3B
export SAVE_DIR=/path/to/new/wordle-run
bash examples/wordle_agentic/run-qwen4-16xh800.sh
```

Set `DRY_RUN=1` to print the command without writing data or connecting to Ray. The launcher defaults to `RAY_ADDRESS=auto` and writes prompts to `$SAVE_DIR/wordle.jsonl` and traces to `$SAVE_DIR/agentic-obs/`.

The default run performs three updates with 16 targets and eight games per target (global batch 128). Each game shares 4,096 generated tokens across turns within a 6,144-token context. The 16 GPUs alternate between training (TP2, PP2, CP1, EP8) and four TP4 rollout engines.

## How a game works

TextArena selects five-letter nouns from the NLTK `en-basic` corpus. The versions above yielded 156 distinct targets. Preview them with `"$WORDLE_PYTHON" examples/wordle_agentic/agent.py --prepare`. To supply your own set, point `WORDLE_WORDS_FILE` to a UTF-8 file with one unique five-letter English word per line. Every target must pass TextArena's dictionary check. The [OpenEnv evaluation list](https://github.com/openenv/OpenEnv/blob/049da18e34a924cd2a6c1b5a079c4221a087e2b3/examples/wordle/secrets30.txt) overlaps the default pool. Exclude evaluation targets from training to measure generalization.

Relax gives all eight games in a group the same hidden target through session metadata. Each game has its own environment. Only the reset draw is restricted to that target. The full guess dictionary stays available.

Each turn the model calls `guess(word)` once. TextArena returns green (G, exact), yellow (Y, misplaced) and gray (X) feedback. A repeated or invalid word earns a warning. Two consecutive invalid moves end the game. There are at most six legal guesses and twelve submissions. The next request includes the assistant message and only the new tool feedback, linked by call ID. Tool observations are excluded from policy loss.

## Reading the scores

| Field                 | Meaning                                                                                                                                                                                                  |
| --------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `reward`              | OpenEnv GRPO training score. A win earns `1 + 0.5 × (1 − legal_guesses / 6)`. Otherwise the score starts at `0.1 × best_greens`, including unfinished games. Each invalid move costs 0.1 in either case. |
| `metadata.env_reward` | Raw TextArena score. A win earns 1. A terminal loss uses `(green + 0.5 × yellow) / 5` from the last legal guess. Unfinished games and losses without a legal guess record 0.                             |
| `metadata.won`        | 1 for a win and 0 otherwise. Average this field to measure win rate.                                                                                                                                     |
| `metadata.wordle`     | Submitted words and feedback. Invalid moves have null marks.                                                                                                                                             |

For example, given `apple`, a game that guesses `ample`, `slate`, `crane`, `brink`, `table`, then `bread` gets **0.4 for training** (four greens on `ample`) and **0.2 from TextArena** (two yellows on `bread`).

A malformed tool call or a truncated reply ends the session without submitting that turn. Previous partial credit and penalties remain. HTTP failures fail the session without writing a score. See the [Agentic rollout guide](../../docs/en/guide/agentic-rollout.md) for metadata reporting.

## Check the agent on CPU

Run `pytest -q -rs tests/cpu/examples/test_wordle_agentic.py` with TextArena and NLTK installed in the test interpreter and `NLTK_DATA` set. The integration tests use real TextArena games and a local Chat Completions stand-in. They skip when the optional dependencies or corpora are missing.
