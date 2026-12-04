# exp-001: memory representation (RQ1, phase 1)

Which board format gives a small model the most score per token? One model, one harness,
a sliding-window memory with the **same context budget** for every format. Only the board
format changes between conditions.

Design doc: `docs/Efficient Memory for Small-Model Agents on ARC-AGI-3.md`.

## Conditions

| Format | What the model sees per step |
|---|---|
| `full_grid` | 64 lines × 64 hex digits (baseline) |
| `diff` | changed cells since the previous frame; full grid on the first frame or large changes |
| `objects` | background color + same-color connected objects (bbox, size) |
| `image` | PNG of the board in the ARC palette (needs a vision model) |
| `agent_encoded` | output of an `encode(grid)` function the model writes once per level |

Episodes are paired by `(game, seed)`, so formats are compared on identical games and seeds.

Memory is a sliding window capped at `context_budget_tokens`. When it overflows it is trimmed
to `memory_refill_fraction` of the budget in one go, so the prompt prefix stays unchanged for
many steps and the server's prefix cache keeps working.

## Metrics (in `metrics.py`)

- **score**: official ARC-AGI-3 score from the toolkit's scorecard, 0-100
- **levels completed**, **actions**
- **board tokens per frame**, **prompt tokens per action**, **total tokens** (incl. encoder overhead)
- **past boards in context**: how many earlier turns fit the budget
- **score per 1M tokens**
- **unparsed action rate**: replies without a valid `ACTION:` line (replaced by a random legal action)
- **paired Δ score vs `full_grid`** with a 95% bootstrap CI, and the token ratio on the same pairs

## Run

On Helios use the root `Makefile` instead (`make smoke`, `make eval CONFIG=...`); see the
repository README for the full workflow.

```bash
uv sync
# smoke test: random policy, no model needed
uv run python exp-001-memory-representation/run_experiment.py \
    --config exp-001-memory-representation/configs/smoke.yaml

# real run: serve a model with an OpenAI-compatible API (vLLM, SGLang, llama.cpp, ...),
# set `llm.model` (and `tokenizer.name` to the model's HF tokenizer) in configs/phase1.yaml
uv run python exp-001-memory-representation/run_experiment.py \
    --config exp-001-memory-representation/configs/phase1.yaml

# local model on Apple Silicon: Qwen3.6-35B-A3B 4-bit via mlx-vlm (serves text and images)
uv sync --group mlx
# APC_* enables the prefix cache (off by default; without it every step re-reads the prompt)
APC_ENABLED=1 APC_NUM_BLOCKS=4096 APC_DISK_ENABLED=0 \
    uv run python -m mlx_vlm.server --model mlx-community/Qwen3.6-35B-A3B-4bit --port 8080
# caffeinate stops macOS idle sleep from pausing the run, even on AC power
caffeinate -dims uv run python exp-001-memory-representation/run_experiment.py \
    --config exp-001-memory-representation/configs/pilot_qwen36_mlx.yaml

# rebuild the report from finished episodes
uv run python exp-001-memory-representation/run_experiment.py --config <config> --report-only
```

Games are downloaded on first use into `environment_files/` (anonymous ARC API key, or
`ARC_API_KEY` in `.env`), then run locally. Set `arcade_mode: offline` once they are cached.

Outputs go to `results/<name>/`: `episodes/*.json` (one result per episode), `logs/*.jsonl`
(lossless per-step log: raw board, reply, action, token counts), `failures.jsonl`,
`report.md` and `figures/`. Re-running skips finished episodes.
