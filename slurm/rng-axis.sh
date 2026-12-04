#!/bin/bash
#SBATCH --account=vulcan
#SBATCH --partition=vulcan-cpu
#SBATCH --qos=vulcan-cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --job-name=rng-infer
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --mail-user=aymsayed@umd.edu
#SBATCH --mail-type=END,FAIL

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

# Run script
cd /fs/nexus-scratch/aymsayed/enso-rl
uv sync
TOTAL_TIMESTEPS=1200000 PREFIX=rng NO_WANDB=1 bash seed_axis_test.sh
TOTAL_TIMESTEPS=1200000 PREFIX=rng REGIME=max_persistence NO_WANDB=1 bash seed_axis_test.sh
uv run scripts/analysis/inference.py --model rng-action --n-rollouts 30 --months 1200
uv run scripts/analysis/inference.py --model rng-weight --n-rollouts 30 --months 1200
uv run scripts/analysis/inference.py --model rng-init --n-rollouts 30 --months 1200
uv run scripts/analysis/inference.py --model rng-batch --n-rollouts 30 --months 1200
uv run scripts/analysis/inference.py --model rng-physics --n-rollouts 30 --months 1200
uv run scripts/analysis/inference.py --model rng --n-rollouts 30 --months 1200
