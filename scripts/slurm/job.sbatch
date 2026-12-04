#!/bin/bash -l
# Generic batch job: runs "$@" inside the project environment.
# Partition, account and resources are passed by the Makefile (make submit / train / sync-gpu).
#SBATCH --job-name=mrr
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
echo "job $SLURM_JOB_ID on $(hostname) [$ARCH], gpus: ${CUDA_VISIBLE_DEVICES:-none}, cmd: $*"
"$@"
