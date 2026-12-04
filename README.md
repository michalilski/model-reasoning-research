# model-reasoning-research

Small-model reasoning and memory experiments on ARC-AGI-3. Library code is in
`src/arc_agi_memory_research/`; each experiment lives in its own `exp-NNN-*/` folder
(see `exp-001-memory-representation/README.md`).

Everything runs through `make`. Run `make` (or `make help`) to list the targets.

## Where things run

Helios is a hybrid cluster. The architecture decides which venv, `uv` binary and modules
are used, and `scripts/env.sh` picks them by `uname -m`:

| Stage | Machine | Arch | How you get there |
|---|---|---|---|
| Edit, git, submit jobs | Helios login node | x86_64 | `ssh login01.helios.cyfronet.pl` |
| Develop, test, smoke runs | laptop, or Helios CPU node (`plgrid`) | x86_64 / arm64 macOS | `make dev` |
| Train, serve, evaluate | Helios GPU node (`plgrid-gpu-gh200`, 4x GH200) | aarch64 | `make train`, `make eval` |

**Never compute on the login node.** Jobs there are killed without notice and abuse can get
the account banned. `make sync/test/lint/smoke/report` refuse to run on the login node;
open a compute shell with `make dev` first. GPU work only ever goes through Slurm.

## How the dual-arch setup works

- **One lockfile for all platforms.** `pyproject.toml` declares `tool.uv.environments`
  for macOS, x86_64 Linux and aarch64 Linux, so `uv.lock` resolves all three.
- **Dependency groups.** `dev` (pytest, ruff) and `gpu` (torch, transformers, and vLLM on
  aarch64 only) are installed by default. `mlx` is for Apple Silicon only.
- **torch per platform.** x86_64 Linux gets the CPU wheel from the PyTorch CPU index, which
  is enough for development. aarch64 Linux gets the CUDA build from PyPI at the version vLLM
  pins. macOS gets the default PyPI wheel.
- **One uv binary per arch.** `make setup` installs uv into `~/.local/uv/{x86_64,aarch64}`,
  and `env.sh` puts the right one on `PATH`. `$HOME` is shared between both architectures,
  so a single `~/.local/bin/uv` cannot serve both.
- **One venv per arch.** `UV_PROJECT_ENVIRONMENT=$MRR_ROOT/venvs/<arch>`, so the x86 and ARM
  venvs never overwrite each other. On a laptop uv uses the usual `.venv`.
- **Python from modules.** Your `~/.bashrc` sets `UV_PYTHON_DOWNLOADS=never`, so `env.sh`
  loads `GCCcore/14.3.0 Python/3.13.5` on x86 and `ML-bundle/25.10` on GH200 (both Python 3.13.5, so dev matches prod). The cluster
  docs require `ML-bundle` to be loaded first on GH200.
- **Caches on scratch.** venvs, the uv cache and `HF_HOME` (model weights) live under
  `MRR_ROOT`, which defaults to `$SCRATCH/model-reasoning-research`. Keeping them there
  avoids the slow, file-count-limited NFS `$HOME`.

`$SCRATCH` deletes data older than 30 days. If a venv breaks after a long break, delete it
with `rm -rf $MRR_ROOT/venvs/<arch>` and run `make sync` / `make sync-gpu` again. To keep
the venvs somewhere persistent, export `MRR_ROOT` (for example under
`$PLG_GROUPS_STORAGE/plggvlareasoning`).

## SDLC

### 0. One-time setup (login node)

```bash
git clone <repo> && cd model-reasoning-research
make setup        # uv for x86_64 + aarch64
make sync-gpu     # queues a short GH200 job: builds the ARM venv, prints the torch/CUDA check
make log          # follow it; expect "cuda available: True"
```

The Slurm account is `$(GRANT)-cpu` or `$(GRANT)-gpu-gh200`, with
`GRANT=plgplgvlareasoning` by default. Override it with `make ... GRANT=<other>`.
`hpc-grants` lists your grants.

### 1. Development (x86)

On a laptop, run `uv sync` and then the same make targets; they run locally.
On Helios:

```bash
make dev                    # interactive shell on a CPU node (CPUS=8, TIME=08:00:00)
make sync                   # x86 venv (CPU torch)
make test lint              # pytest + ruff
make smoke                  # exp-001 end to end with a random policy, no model needed
make format                 # ruff --fix + format
```

Edit code anywhere (login node editor, IDE over SSH). Run code only inside `make dev`.
Each lock change is made once with `make lock`, and the same `uv.lock` serves all
platforms. Every job runs `uv run --locked`, so a stale lock fails fast instead of drifting.

### 2. Training (ARM GH200 via Slurm)

```bash
make train CMD="python exp-00X-.../train.py --config ..." GPUS=4 TIME=24:00:00
make jobs                   # squeue
make log                    # tail newest logs/<job>-<id>.out
```

Each GPU comes with 16 CPUs and 110 GB of RAM (`CPUS_PER_GPU`, `MEM_PER_GPU_GB`). The
node-proportional maximum is 72 CPUs and about 120 GB. The partition limit is 48 h. Shorter,
realistic `TIME` values get scheduled sooner. For short interactive debugging on a GPU node,
use `make gpu-shell` (1 GPU, 1 h).

Write checkpoints to `$SCRATCH` while a job runs, and copy anything worth keeping to group
storage (`$PLG_GROUPS_STORAGE/plggvlareasoning`) afterwards.

### 3. Evaluation (ARM GH200 via Slurm)

`make eval` starts one job that serves the config's `llm.model` with vLLM on the node's GPUs.
The job waits for the server, runs `run_experiment.py` against `http://127.0.0.1:8000/v1`,
then stops the server.

```bash
# set llm.model in the config to a HF model id (llm.base_url stays http://localhost:8000/v1)
make eval CONFIG=exp-001-memory-representation/configs/phase1.yaml GPUS=1 TIME=12:00:00
make eval CONFIG=... VLLM_ARGS="--max-model-len 32768 --enable-prefix-caching"
```

The vLLM server log goes to `logs/vllm-<jobid>.log`. Model weights are cached in `$HF_HOME`.
GPU nodes have internet access, so the first run downloads the model.

### 4. Analysis

```bash
make report CONFIG=...      # rebuild report.md and figures from finished episodes (in make dev)
```

Results land in the config's `output_dir`. Re-running skips finished episodes, so a timed-out
eval job can simply be resubmitted.

## Layout

```
Makefile                 entrypoints (make help)
scripts/env.sh           arch-aware env: modules, uv, venv, caches, login-node guard
scripts/run.sh           runs a command with env.sh, refusing the login node
scripts/devrc            init file for make dev / make gpu-shell shells
scripts/bootstrap.sh     installs uv for both architectures
scripts/check_gpu.py     python / torch / CUDA report
scripts/config_value.py  reads a dotted key from a YAML config
scripts/slurm/job.sbatch generic batch job (make train / submit-cpu / sync-gpu)
scripts/slurm/eval.sbatch vLLM server + experiment in one GH200 job
src/                     library code
exp-NNN-*/               experiments (configs, runners, reports)
logs/                    Slurm and vLLM logs (git-ignored)
```
