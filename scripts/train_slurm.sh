#!/usr/bin/env bash
#SBATCH --job-name=udpreg
#SBATCH --partition=gpu-L40S-open
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00

set -euo pipefail
: "${UDPREG_PYTHON:?Set UDPREG_PYTHON to the Python executable with UDPReg dependencies}"
: "${UDPREG_DATA_ROOT:?Set UDPREG_DATA_ROOT to the prepared 2 cm dataset}"
: "${UDPREG_OUTPUT:?Set UDPREG_OUTPUT to a new experiment directory}"
cd "${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"

exec "$UDPREG_PYTHON" main.py configs/train/indoor.yaml \
    --root "$UDPREG_DATA_ROOT" --device cuda --snapshot-dir "$UDPREG_OUTPUT" "$@"
