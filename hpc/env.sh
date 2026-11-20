# Sourced by the Sol sbatch scripts: paths and caches under scratch.
ROOT=/scratch/xzhan742/hx5lab
ENV=$ROOT/envs/jaxwarp
export PIP_CACHE_DIR=$ROOT/cache/pip CONDA_PKGS_DIRS=$ROOT/cache/mamba TMPDIR=$ROOT/tmp
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONPATH=$ROOT/repo
export HX5LAB_REPO_ROOT=$ROOT/repo HX5LAB_OUTPUT_ROOT=$ROOT/out WARP_CACHE_PATH=$ROOT/cache/warp
mkdir -p "$ROOT/logs" "$ROOT/out" "$TMPDIR"
