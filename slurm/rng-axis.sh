#!/bin/bash
#SBATCH --account=nexus
#SBATCH --partition=tron
#SBATCH --qos=high
#SBATCH --cpus-per-task=11
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-4
#SBATCH --job-name=rng5
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --mail-user=aymsayed@umd.edu
#SBATCH --mail-type=END,FAIL

# Randomness-axis sweep (pin-four-vary-one) on the current XRO step, action penalty 0.2
# (same as m5), final policy kept. One array task per axis: 10 seeds of that axis in
# parallel; task 0 also trains the all-pinned baseline rng5_seed0. Each axis is then
# scored by inference.py on the same 30 paired rollouts (master seed 42).
# Analysis: notebooks/seed_sensitivity.ipynb with RNG_PREFIX=rng5.

# Load shell config
export WANDB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export UV_LINK_MODE=copy
export WANDB_MODE=offline
export PYTHONUNBUFFERED=1
# allow only 1 thread per process
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

AXES_ALL=(weight action batch init physics)
TASK=${SLURM_ARRAY_TASK_ID:-0}
AXIS=${AXES_ALL[$TASK]}
PREFIX=rng5
BASE=0; [ "$TASK" = "0" ] && BASE=1

# Run script
cd /fs/nexus-scratch/aymsayed/enso-rl
uv sync

AXES=$AXIS AXIS_BASELINE=$BASE PENALTY=0.2 PREFIX=$PREFIX TOTAL_TIMESTEPS=1200000 \
  NO_WANDB=1 JOBS=$SLURM_CPUS_PER_TASK LOGDIR=logs/sweep_$PREFIX bash seed_axis_test.sh

uv run scripts/analysis/inference.py --model $PREFIX-$AXIS --n-rollouts 30 --months 1200
if [ "$BASE" = "1" ]; then
  uv run scripts/analysis/inference.py --model $PREFIX --n-rollouts 30 --months 1200
fi
