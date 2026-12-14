#!/bin/bash
#
# One-time ixachi environment setup (login node only, never with sbatch).
#
#   bash deploy/slurm/ixachi-setup-env.sh                 # CPU env (GE/final)
#   WITH_VLLM=1 bash deploy/slurm/ixachi-setup-env.sh      # + vLLM serving
#
# Everything is cluster-module based: python/miniforge provides conda, and
# the environment itself is a conda prefix inside this project on LUSTRE, so
# it is visible from the login node and from compute nodes alike. No `uv`,
# no `$HOME` installs.
#
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_DIR"

echo "Project: $PROJECT_DIR"

# vLLM pulls a very large dependency stack. Keep pip's temporary extraction
# files on LUSTRE and avoid filling the login node's /tmp or $HOME cache.
PIP_TMP_DIR="${PIP_TMP_DIR:-$PROJECT_DIR/.pip-tmp}"
mkdir -p "$PIP_TMP_DIR"
export TMPDIR="$PIP_TMP_DIR"
export PIP_NO_CACHE_DIR=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
echo "pip temp: $TMPDIR (no pip cache)"

command -v module >/dev/null 2>&1 || {
    echo "ERROR: 'module' not available; run this on the ixachi login node." >&2
    exit 1
}
module load python/miniforge || {
    echo "ERROR: could not load module python/miniforge." >&2
    exit 1
}
module list || true

eval "$(conda shell.bash hook)"

ENV_PREFIX="${CONDA_ENV:-$PROJECT_DIR/.conda-env}"
if [ ! -d "$ENV_PREFIX" ]; then
    conda create -y -p "$ENV_PREFIX" python=3.12
fi

conda activate "$ENV_PREFIX"
python -m pip install --no-cache-dir -U pip
python -m pip install --no-cache-dir -e ".[llamea]"
if [ "${WITH_VLLM:-0}" = "1" ]; then
    python -m pip install --no-cache-dir -e ".[vllm]"
fi

mkdir -p logs results models

python -c "import mohh; print('mohh OK')"
mohh --help >/dev/null && echo "mohh OK"
python -c "import huggingface_hub; print('huggingface_hub OK')" \
    || echo "AVISO: huggingface_hub missing (needed only to download weights)."
if [ "${WITH_VLLM:-0}" = "1" ]; then
    python -c "import vllm; print('vllm OK', vllm.__version__)" \
        || echo "AVISO: vllm not importable."
fi

echo "Environment ready in $ENV_PREFIX"
echo "Submit jobs with: sbatch deploy/slurm/ge-search.slrm"
