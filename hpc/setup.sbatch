#!/usr/bin/env bash
# One-time CPU job: Python env with the same pins as the local base env (MJX-Warp + JAX + brax).
#SBATCH --job-name=hx5-setup
#SBATCH --account=grp_hbenamor
#SBATCH --partition=lightwork
#SBATCH --qos=public
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --export=NONE
#SBATCH --output=/scratch/xzhan742/hx5lab/logs/%x-%j.out

set -euo pipefail
source /scratch/xzhan742/hx5lab/repo/hpc/env.sh
module purge
module load mamba/latest
[[ -e $ENV ]] && { echo "Environment already exists: $ENV"; exit 1; }
mamba create --yes --override-channels -c conda-forge -p "$ENV" python=3.13 pip
source activate "$ENV"
pip install 'jax[cuda12]==0.11.2' mujoco==3.7.0 mujoco-mjx==3.7.0 mujoco-warp==3.7.0 warp-lang==1.12.0 \
  brax==0.14.2 flax==0.12.9 optax==0.2.8 numpy==2.4.4 scipy==1.17.1
pip freeze > "$ROOT/logs/pip-freeze-$SLURM_JOB_ID.txt"
python -c "import jax, mujoco, mujoco_warp, warp, brax, optax; print('OK', jax.__version__, mujoco.__version__)"
