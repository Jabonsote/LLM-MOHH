#!/bin/bash
#
# Chain the whole experiment on the cluster with afterok dependencies:
#
#   LLM search ─┐
#               ├─> final evaluation (array) ─> figures/tables
#   GE search  ─┘
#
# Usage:
#   CONFIG_LLM=configs/llamea/long-run.json \
#   CONFIG_GE=configs/ge/long-run.json \
#   CONFIG_FINAL=configs/evaluation/final.json \
#   ./deploy/slurm/submit-pipeline.sh
#
# Every stage submits only if the previous one was scheduled.

set -euo pipefail

CONFIG_LLM="${CONFIG_LLM:?define CONFIG_LLM=path/to/llamea.json}"
CONFIG_GE="${CONFIG_GE:?define CONFIG_GE=path/to/ge.json}"
CONFIG_FINAL="${CONFIG_FINAL:?define CONFIG_FINAL=path/to/final-eval.json}"
LLM_OUTPUT="${LLM_OUTPUT:-results/llm-search}"
GE_OUTPUT="${GE_OUTPUT:-results/ge-search}"
FINAL_OUTPUT="${FINAL_OUTPUT:-results/final-eval}"
ARRAY_SIZE="${ARRAY_SIZE:-50}"

llm_job=$(CONFIG="$CONFIG_LLM" OUTPUT="$LLM_OUTPUT" \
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
