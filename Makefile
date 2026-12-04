SHELL := /bin/bash
.DEFAULT_GOAL := help

GRANT ?= plgplgvlareasoning
TIME ?= 04:00:00
CPUS ?= 8
GPUS ?= 1
CPUS_PER_GPU ?= 16
MEM_PER_GPU_GB ?= 110
CONFIG ?= exp-001-memory-representation/configs/smoke.yaml
CMD ?=
VLLM_ARGS ?=
EXP := exp-001-memory-representation/run_experiment.py

ON_HELIOS := $(SCRATCH)
RUN := $(if $(ON_HELIOS),scripts/run.sh)
ENV := $(if $(ON_HELIOS),source scripts/env.sh &&)
UV_RUN := $(RUN) uv run --locked

CPU_ALLOC = -p plgrid -A $(GRANT)-cpu -c $(CPUS) --mem-per-cpu=2G -t $(TIME)
GPU_ALLOC = -p plgrid-gpu-gh200 -A $(GRANT)-gpu-gh200 --gres=gpu:$(GPUS) \
	-c $$(( $(GPUS) * $(CPUS_PER_GPU) )) --mem=$$(( $(GPUS) * $(MEM_PER_GPU_GB) ))G -t $(TIME)
SUBMIT = mkdir -p logs && sbatch

.PHONY: help setup dev gpu-shell lock sync test lint format smoke report \
	sync-gpu train submit-cpu eval jobs log

help: ## Show this help
	@awk 'BEGIN {FS = ":.*## "} /^##@/ {printf "\n%s\n", substr($$0, 5)} \
		/^[a-z-]+:.*## / {printf "  \033[36m%-11s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

##@ Setup (login node)
setup: ## Install uv for x86_64 and aarch64 into ~/.local/uv/<arch>
	scripts/bootstrap.sh

lock: ## Re-resolve uv.lock for macOS, x86 Linux and ARM Linux
	$(ENV) uv lock

##@ Development (x86: laptop or Helios CPU node)
dev: TIME = 08:00:00
dev: ## Interactive x86 shell on a Helios CPU node (CPUS, TIME)
	srun $(CPU_ALLOC) --pty bash --init-file scripts/devrc

sync: ## Install the venv for the current architecture
	$(RUN) uv sync --locked

test: ## Run tests
	$(UV_RUN) pytest

lint: ## Ruff lint and format check
	$(UV_RUN) ruff check . && $(UV_RUN) ruff format --check .

format: ## Ruff autofix and format
	$(UV_RUN) ruff check --fix . && $(UV_RUN) ruff format .

smoke: ## exp-001 smoke run with a random policy, no model needed
	$(UV_RUN) python $(EXP) --config exp-001-memory-representation/configs/smoke.yaml

report: ## Rebuild the report of CONFIG from finished episodes
	$(UV_RUN) python $(EXP) --config $(CONFIG) --report-only

##@ Training and evaluation (ARM GH200, always through Slurm)
gpu-shell: TIME = 01:00:00
gpu-shell: ## Interactive GH200 shell for short debugging (GPUS, TIME)
	srun $(GPU_ALLOC) --pty bash --init-file scripts/devrc

sync-gpu: TIME = 01:00:00
sync-gpu: ## Build the ARM venv on a GH200 node and check CUDA
	$(SUBMIT) $(GPU_ALLOC) -J mrr-sync scripts/slurm/job.sbatch \
		bash -c 'uv sync --locked && uv run --locked python scripts/check_gpu.py'

train: ## Submit CMD to GH200 nodes, e.g. CMD="python train.py" (GPUS, TIME)
	$(SUBMIT) $(GPU_ALLOC) -J mrr-train scripts/slurm/job.sbatch uv run --locked $(CMD)

eval: ## Serve CONFIG's llm.model with vLLM and run exp-001 (GPUS, TIME, VLLM_ARGS)
	$(SUBMIT) $(GPU_ALLOC) scripts/slurm/eval.sbatch $(CONFIG) $(VLLM_ARGS)

submit-cpu: ## Submit CMD to an x86 CPU node (CPUS, TIME)
	$(SUBMIT) $(CPU_ALLOC) -J mrr-cpu scripts/slurm/job.sbatch uv run --locked $(CMD)

##@ Monitoring
jobs: ## Show my queued and running jobs
	squeue --me -o '%.10i %.12j %.18P %.8T %.10M %.10l %R'

log: ## Follow the newest job log
	tail -f "$$(ls -t logs/*.out | head -1)"
