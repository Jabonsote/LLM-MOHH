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
#   3. Submits two CPU worker nodes plus one GPU coordinator. The workers
#      consume the coordinator's shared LUSTRE queue.
#
# Options by environment:
#   MODEL / MODEL_PROFILE  model id or profile (default openai/gpt-oss-20b)
#   CONFIG                 LLaMEA config (default below)
#   OUTPUT                 search output dir (default results/llm-search)
#   CPUS / MEM / TIME      GPU job sizing (default 52 / 96G / 1-00:00:00)
#   LLM_NODES              CPU worker nodes (default 2)
#   LLM_TASKS_PER_NODE     CPU workers per node (default 25 for 50 instances)
#   MOHH_SEED              replica seed (one search per node/generation;
#                          replicate per node with different seeds, and
#                          shard the final evaluation across nodes)
#   WAIT=1                 wait for the job and tail its log
#   RESUME_IN_PLACE=1      reuse OUTPUT instead of creating a timestamped copy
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
CONFIG="${CONFIG:-configs/llamea/cluster-50-experiment.json}"
OUTPUT="${OUTPUT:-results/llm-search}"
if [ -n "${RESUME_FROM:-}" ]; then
    [ -f "$RESUME_FROM/run.json" ] || { echo "Missing resume run.json" >&2; exit 1; }
    case "$CONFIG" in
        /tmp/*|/var/tmp/*)
            echo "ERROR: CONFIG must be on shared project storage, not $CONFIG" >&2
            exit 1
            ;;
    esac
    export RESUME_FROM
    if [ "${RESUME_IN_PLACE:-0}" != "1" ]; then
        OUTPUT="$OUTPUT-resume-$(date +%Y%m%d-%H%M%S)"
    fi
fi
CPUS="${CPUS:-52}"
MEM="${MEM:-96G}"
TIME="${TIME:-1-00:00:00}"
LLM_NODES="${LLM_NODES:-2}"
LLM_TASKS_PER_NODE="${LLM_TASKS_PER_NODE:-25}"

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

# 3. Submit the distributed LLaMEA run: CPU workers first, then the GPU
# coordinator. The pipeline creates the shared queue and exports it to both.
LLM_NODES="$LLM_NODES" \
LLM_TASKS_PER_NODE="$LLM_TASKS_PER_NODE" \
LLM_CPUS="$CPUS" LLM_MEM="$MEM" TIME_LLM="$TIME" \
MODEL="$MODEL" MODEL_PROFILE="$MODEL_PROFILE" \
CONFIG_LLM="$CONFIG" LLM_OUTPUT="$OUTPUT" WAIT="${WAIT:-0}" \
bash deploy/slurm/submit-pipeline.sh llm
