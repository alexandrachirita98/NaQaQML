#!/bin/bash
#SBATCH --job-name=hqcnn-prep
#SBATCH --partition=haswell
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
PROJ=/export/projects/grai/NaQaQML

# This is the single most common batch-script bug.
source $PROJ/venv/bin/activate

cd $PROJ

echo "node=$(hostname) job=$SLURM_JOB_ID"
df -h "$HOME" | tail -1          # quota canary: how full were you at start

python scripts/prepare_data.py \
  --datasets dermamnist breastmnist retinamnist \
  --fractions 0.10 0.25 0.50 1.00 \
  --seeds 0 1 2 3 4 \
  --out data/

echo "--- sizes ---"
du -sh data/medmnist data/processed data/corrupted
