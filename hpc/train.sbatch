#!/usr/bin/env bash
# One RL run on one A100. Usage: sbatch -J NAME [-t ...] train.sbatch <module> [args...]
# e.g. sbatch -J repose_pre train.sbatch robotics.policies.rl.repose_train --steps 2000000000 --out /scratch/.../out/rl/repose/pre
#SBATCH --account=grp_hbenamor
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --export=NONE
#SBATCH --output=/scratch/xzhan742/hx5lab/logs/%x-%j.out

set -euo pipefail
source /scratch/xzhan742/hx5lab/repo/hpc/env.sh
module purge
module load mamba/latest
source activate "$ENV"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
# Warp allocates outside JAX's pool: leave it room
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.5
cd "$ROOT/repo"
python -m "$@"
