#!/bin/bash -l
# Serve the config's llm.model with vLLM on this GH200 node, then run the experiment against it.
# Usage (via Makefile): sbatch ... eval.sbatch <config.yaml> [extra vllm serve args]
#SBATCH --job-name=mrr-eval
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh

CONFIG="$1"
shift
PORT="${VLLM_PORT:-8000}"
MODEL="$(uv run --locked python scripts/config_value.py "$CONFIG" llm.model)"
GPUS="$(nvidia-smi -L | wc -l)"

wait_for_server() {
    local deadline=$((SECONDS + ${VLLM_STARTUP_TIMEOUT:-1800}))
    until curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null; do
        kill -0 "$SERVER_PID" 2>/dev/null || { echo "vLLM exited during startup" >&2; return 1; }
        ((SECONDS < deadline)) || { echo "vLLM startup timed out" >&2; return 1; }
        sleep 10
    done
}

echo "serving $MODEL on :$PORT with $GPUS GPU(s)"
uv run --locked vllm serve "$MODEL" --port "$PORT" --tensor-parallel-size "$GPUS" "$@" \
    > "logs/vllm-$SLURM_JOB_ID.log" 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT

wait_for_server
uv run --locked python exp-001-memory-representation/run_experiment.py --config "$CONFIG"
