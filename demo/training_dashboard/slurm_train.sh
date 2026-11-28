#!/bin/bash
# Train the DeepQExpert comparison on a Slurm cluster: one array task per (variant, seed).
# Adapt the #SBATCH lines (partition, account, time) to your cluster, then, from the root of the repository:
#
#   mkdir -p slurm_logs
#   sbatch demo/training_dashboard/slurm_train.sh                      # 2 variants x 5 seeds = 10 tasks
#   sbatch demo/training_dashboard/slurm_train.sh --expert_rho_threshold 0.8 --study demo80
#
# Arguments given to sbatch after the script are passed to run_training.py (same for every task).
# See demo/training_dashboard/README.md.
#
#SBATCH --job-name=deepq-expert-demo
#SBATCH --array=0-9
#SBATCH --partition=cpu
#SBATCH --qos=high
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm_logs/%x_%A_%a.out
#SBATCH --error=slurm_logs/%x_%A_%a.err
##SBATCH --nodelist=bullx

set -euo pipefail

VARIANTS=(expert baseline)
SEEDS=(0 1 2 3 4)
TASK=${SLURM_ARRAY_TASK_ID:-0}
VARIANT=${VARIANTS[$((TASK % ${#VARIANTS[@]}))]}
SEED=${SEEDS[$((TASK / ${#VARIANTS[@]}))]}

# Activate the python environment where ExpertAgent is installed, for example:
# module load anaconda && conda activate T2.1
# source ~/venvs/expertagent/bin/activate

# Where the runs are written (keep it on a disk shared with the login node). By default: <repository>/local_data
# with an editable install (pip install -e .), else ~/.cache/ExpertAgent/local_data.
# export EXPERTAGENT_LOCAL_DATA=$HOME/T2.1_deep_expert/local_data

# no GPU needed: the network is small and ExpertOp4Grid runs on CPU
export CUDA_VISIBLE_DEVICES=""

echo "task ${TASK}: variant ${VARIANT}, seed ${SEED}, on $(hostname)"
python demo/training_dashboard/run_training.py --variant "${VARIANT}" --seed "${SEED}" "$@"
