#!/bin/bash
#SBATCH --account=nexus
#SBATCH --partition=tron
#SBATCH --qos=high
#SBATCH --cpus-per-task=10
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=s5
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --mail-user=aymsayed@umd.edu
#SBATCH --mail-type=END,FAIL

# s5: single-year agents matched to m5 (action penalty 0.2, current "end_state" XRO step,
# final policy kept). 10 seeds trained in parallel (one per CPU), then inference on the
# same 30 paired rollouts as m5 (master seed 42). Used for Supplementary S3 (m5 vs s5).

export WANDB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export UV_LINK_MODE=copy
export WANDB_MODE=offline
export PYTHONUNBUFFERED=1
# allow only 1 thread per process
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

cd /fs/nexus-scratch/aymsayed/enso-rl
uv sync
make train-quick name=s5 action_penalty=0.2 target=single
