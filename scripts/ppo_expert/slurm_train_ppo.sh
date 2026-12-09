#!/bin/bash
# Train the PPO variants on a Slurm cluster: one array task per (variant, seed). From the root of the repository:
#
#   mkdir -p slurm_logs
#   VARIANTS="raw danger taught" sbatch --array=0-14 scripts/ppo_expert/slurm_train_ppo.sh --timesteps 100000 --study ppo
#
# Arguments given to sbatch after the script are passed to train_ppo.py (same for every task).
# Task i trains variant VARIANTS[i % number of variants] with seed SEEDS[i / number of variants].
# See scripts/ppo_expert/README.md.
#
#SBATCH --job-name=ppo-expert
#SBATCH --array=0-14
#SBATCH --partition=cpu
#SBATCH --qos=high
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=2-00:00:00
#SBATCH --output=slurm_logs/%x_%A_%a.out
#SBATCH --error=slurm_logs/%x_%A_%a.err

set -euo pipefail

read -r -a VARIANTS <<< "${VARIANTS:-raw danger taught}"
read -r -a SEEDS <<< "${SEEDS:-0 1 2 3 4}"
TASK=${SLURM_ARRAY_TASK_ID:-0}
if (( TASK >= ${#VARIANTS[@]} * ${#SEEDS[@]} )); then
    echo "task ${TASK}: nothing to do (${#VARIANTS[@]} variants x ${#SEEDS[@]} seeds), check --array" >&2
    exit 0
fi
VARIANT=${VARIANTS[$((TASK % ${#VARIANTS[@]}))]}
SEED=${SEEDS[$((TASK / ${#VARIANTS[@]}))]}

# Activate the python environment where ExpertAgent is installed, for example:
# module load anaconda && conda activate T2.1

# Where the runs are written (keep it on a disk shared with the login node). By default: <repository>/local_data
# export EXPERTAGENT_LOCAL_DATA=$HOME/T2.1_deep_expert/local_data

export CUDA_VISIBLE_DEVICES=""

echo "task ${TASK}: variant ${VARIANT}, seed ${SEED}, on $(hostname)"
python scripts/ppo_expert/train_ppo.py --variant "${VARIANT}" --seed "${SEED}" --threads "${SLURM_CPUS_PER_TASK:-4}" "$@"
