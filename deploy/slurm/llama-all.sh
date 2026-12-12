#!/bin/bash
#
# ONE command for a complete LLaMEA search on ixachi (login node).
#
#   bash deploy/slurm/llama-all.sh
#   bash deploy/slurm/llama-all.sh openai/gpt-oss-20b
#   MODEL_PROFILE=qwen38-mxfp4 bash deploy/slurm/llama-all.sh
#
# What it does, in order (same idea as the old llamea-all.sh):
#   1. Loads the cluster module python/miniforge and prepares the local
#      .conda-env WITH vLLM if that is the first run (nothing else to do:
#      every later run sees the environment already ready).
#   2. Verifies the model weights in the persistent models root. First time
#      ever (or when incomplete): downloads them HERE on the login node,
#      which has internet, and verifies them. When already present, it only
#      checks that the folder is complete and moves on: no download, no
#      waiting.
#   3. Submits ONE GPU job that serves the model with vLLM and runs the
#      search against it on the same node.
#
# Options by environment:
#   MODEL / MODEL_PROFILE  model id or profile (default openai/gpt-oss-20b)
#   CONFIG                 LLaMEA config (default below)
#   OUTPUT                 search output dir (default results/llm-search)
#   CPUS / MEM / TIME      job sizing (default 24 / 96G / 1-00:00:00)
#   MOHH_SEED              replica seed (one search per node/generation;
#                          replicate per node with different seeds, and
#                          shard the final evaluation across nodes)
#   WAIT=1                 wait for the job and tail its log
#   HF_DOWNLOAD_WORKERS    parallel download threads (default 8)
#
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
PROJECT_DIR="$PWD"

if [ -n "${SLURM_JOB_ID:-}" ]; then
    echo "ERROR: this command submits a job; run it on the login node," >&2
    echo "       not inside a SLURM job (SLURM_JOB_ID=$SLURM_JOB_ID)." >&2
    exit 1
fi

MODEL_PROFILE="${MODEL_PROFILE:-gpt-oss-20b}"
case "$MODEL_PROFILE" in
    gpt-oss-20b)    MODEL="${MODEL:-openai/gpt-oss-20b}" ;;
    qwen38-mxfp4)   MODEL="${MODEL:-RedHatAI/Qwen3.8-27B-MXFP4}" ;;
    qwen3-32b-awq)  MODEL="${MODEL:-Qwen/Qwen3-32B-AWQ}" ;;
    *) MODEL="${MODEL:-$MODEL_PROFILE}" ;;
esac
if [ -n "${1:-}" ]; then
    MODEL="$1"
fi
CONFIG="${CONFIG:-configs/validation/llamea-cluster-experiment.json}"
OUTPUT="${OUTPUT:-results/llm-search}"
CPUS="${CPUS:-24}"
MEM="${MEM:-96G}"
TIME="${TIME:-1-00:00:00}"
JOB_NAME="${JOB_NAME:-mohh-llamea-gpu}"

mkdir -p logs results models "$OUTPUT"

command -v module >/dev/null 2>&1 || {
    echo "ERROR: 'module' not available; run this on the ixachi login node." >&2
    exit 1
}
module load python/miniforge || {
    echo "ERROR: could not load module python/miniforge." >&2
    exit 1
}
eval "$(conda shell.bash hook)"

# 1. Environment: prepare .conda-env with vLLM only on the very first run.
#    find_spec checks installation without importing vllm (no CUDA needed
#    on the login node).
ENV_PREFIX="${CONDA_ENV:-$PROJECT_DIR/.conda-env}"
if [ ! -x "$ENV_PREFIX/bin/python" ] \
    || ! "$ENV_PREFIX/bin/python" -c \
        "import importlib.util as u; import mohh; assert u.find_spec('vllm')" \
        >/dev/null 2>&1; then
    echo "First run: preparing .conda-env with vLLM (can take a few minutes) ..."
    CONDA_ENV="$ENV_PREFIX" WITH_VLLM=1 \
        bash deploy/slurm/ixachi-setup-env.sh
fi
conda activate "$ENV_PREFIX"

export MOHH_MODELS_DIR="${MOHH_MODELS_DIR:-$PROJECT_DIR/models}"
export MOHH_AUTO_MODELS=1
export HF_DOWNLOAD_WORKERS="${HF_DOWNLOAD_WORKERS:-8}"
echo "Models root: $(python -c "from mohh.infrastructure.model_management import models_root; print(models_root())")"

# 2. Weights: download once on first run; verify-only afterwards.
python - "$MODEL" <<'PY'
import sys

from mohh.infrastructure.model_management import ensure_model

path = ensure_model(sys.argv[1])
print(f"Model ready: {sys.argv[1]} -> {path}")
PY

# 3. Exactly one GPU job.
echo "Submitting one GPU job (vLLM + LLaMEA search) ..."
JOB="$(MODEL="$MODEL" CONFIG="$CONFIG" OUTPUT="$OUTPUT" \
    sbatch --parsable --export=ALL \
    --job-name="$JOB_NAME" \
    --cpus-per-task="$CPUS" --mem="$MEM" --time="$TIME" \
    deploy/slurm/llamea-gpu.slrm)"
echo "  job:    $JOB"
echo "  log:    logs/mohh-llamea-gpu-${JOB}.out"
echo "  err:    logs/mohh-llamea-gpu-${JOB}.err"
echo "  vllm:   $OUTPUT/vllm-server.log"

if [ "${WAIT:-0}" = "1" ]; then
    echo "Waiting for job $JOB ..."
    while squeue -h -j "$JOB" 2>/dev/null | grep -q .; do
        sleep 30
    done
    tail -n 80 "logs/mohh-llamea-gpu-${JOB}.out" 2>/dev/null || true
    tail -n 40 "logs/mohh-llamea-gpu-${JOB}.err" 2>/dev/null || true
fi

echo
echo "Monitor with:"
echo "  squeue -u \$USER"
echo "  tail -f logs/mohh-llamea-gpu-${JOB}.out"
echo "  tail -f $OUTPUT/vllm-server.log"
