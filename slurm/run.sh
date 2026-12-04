#!/bin/bash
#SBATCH --account=vulcan
#SBATCH --partition=vulcan-cpu
#SBATCH --qos=vulcan-cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --job-name=run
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
make full-quick name=s2 target=single
# make precursor name=m1
