#!/bin/bash
#
# Chain the whole experiment on the cluster with afterok dependencies:
#
#   vLLM server (persistent GPU job) ─> LLM search ─┐
#                                                    ├─> final evaluation (array)
#   GE search ───────────────────────────────────────┘
#
# Usage:
#   MODEL=<hf-id> CONFIG_LLM=configs/llamea/long-run.json \
#   CONFIG_GE=configs/ge/long-run.json \
#   CONFIG_FINAL=configs/evaluation/final.json \
#   ./deploy/slurm/submit-pipeline.sh
#
# The vLLM server is submitted separately (it stays up until its time limit);
# the LLM search connects to its node via LLAMEA_SERVER_HOST. Set
# WITH_VLLM=0 to skip the server submission (e.g. an already running one).
# Every stage submits only if the previous one was scheduled.

set -euo pipefail

CONFIG_LLM="${CONFIG_LLM:?define CONFIG_LLM=path/to/llamea.json}"
CONFIG_GE="${CONFIG_GE:?define CONFIG_GE=path/to/ge.json}"
CONFIG_FINAL="${CONFIG_FINAL:?define CONFIG_FINAL=path/to/final-eval.json}"
LLM_OUTPUT="${LLM_OUTPUT:-results/llm-search}"
GE_OUTPUT="${GE_OUTPUT:-results/ge-search}"
FINAL_OUTPUT="${FINAL_OUTPUT:-results/final-eval}"
ARRAY_SIZE="${ARRAY_SIZE:-50}"
WITH_VLLM="${WITH_VLLM:-1}"
MODEL="${MODEL:-}"

if [ "$WITH_VLLM" = "1" ]; then
    if [ -z "$MODEL" ]; then
        echo "error: define MODEL=<hf-id> for the vLLM server (or WITH_VLLM=0)" >&2
        exit 1
    fi
    vllm_job=$(MODEL="$MODEL" sbatch --parsable deploy/slurm/vllm-server.slrm)
    echo "vLLM server      : $vllm_job (model $MODEL)"
fi

llm_job=$(CONFIG="$CONFIG_LLM" OUTPUT="$LLM_OUTPUT" \
    LLAMEA_SERVER_HOST="${LLAMEA_SERVER_HOST:-127.0.0.1}" \
    sbatch --parsable deploy/slurm/llm-search.slrm)
echo "LLM search       : $llm_job"

ge_job=$(CONFIG="$CONFIG_GE" OUTPUT="$GE_OUTPUT" \
    sbatch --parsable deploy/slurm/ge-search.slrm)
echo "GE search        : $ge_job"

final_job=$(CONFIG="$CONFIG_FINAL" OUTPUT="$FINAL_OUTPUT" \
    ARTIFACT_DIRS="$LLM_OUTPUT $GE_OUTPUT" \
    sbatch --parsable --array="0-$((ARRAY_SIZE - 1))" \
    --dependency="afterok:$llm_job:$ge_job" \
    deploy/slurm/final-evaluation.slrm)
echo "Final evaluation : $final_job (after ${llm_job}, ${ge_job})"
