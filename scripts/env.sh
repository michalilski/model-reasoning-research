# Source me. Architecture-aware environment for Helios:
# x86_64 (login + CPU nodes, development) and aarch64 (GH200 nodes, training and inference).

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARCH="$(uname -m)"

export HPC_GRANT="${HPC_GRANT:-plgplgvlareasoning}"
export MRR_ROOT="${MRR_ROOT:-$SCRATCH/model-reasoning-research}"

export PATH="$HOME/.local/uv/$ARCH:$PATH"
export UV_PROJECT_ENVIRONMENT="$MRR_ROOT/venvs/$ARCH"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$MRR_ROOT/uv-cache}"
export UV_PYTHON_PREFERENCE=only-system
export HF_HOME="${HF_HOME:-$MRR_ROOT/hf}"

on_login_node() {
    [[ "$(hostname)" == login* && -z "${SLURM_JOB_ID:-}" ]]
}

require_compute_node() {
    if on_login_node; then
        echo "error: '$*' must run on a compute node, not the login node." >&2
        echo "       use 'make dev' (x86 CPU shell) or 'make gpu-shell' (GH200) first." >&2
        return 1
    fi
}

load_modules() {
    type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
    case "$ARCH" in
        x86_64) module load GCCcore/14.3.0 Python/3.13.5 >/dev/null 2>&1 ;;
        aarch64) module load ML-bundle/25.10 >/dev/null 2>&1 ;;
    esac || { echo "error: failed to load modules for $ARCH" >&2; return 1; }
}

mkdir -p "$MRR_ROOT" "$REPO_ROOT/logs"
load_modules
