#!/bin/bash
#SBATCH --account=vulcan
#SBATCH --partition=vulcan-dpart
#SBATCH --qos=vulcan-medium
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=small-run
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
# make train-quick name=m1
make precursor name=m1
