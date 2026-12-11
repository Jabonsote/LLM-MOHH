#!/bin/bash
#
# Chain the whole experiment on the cluster. The vLLM server is a
# persistent GPU job (submitted separately; it stays up until its time
# limit) and the LLM search waits for its HTTP endpoint. Final evaluation
# depends on the two search jobs.
#
# Usage (server already running; give its node):
#   LLAMEA_SERVER_HOST=<node> \
#   CONFIG_LLM=configs/llamea/cluster-experiment.json \
#   CONFIG_GE=configs/ge/long-run.json \
#   CONFIG_FINAL=configs/evaluation/final.json \
#   ./deploy/slurm/submit-pipeline.sh
#
# To launch a fresh server instead, submit it yourself first and pass
# its printed node via LLAMEA_SERVER_HOST (the pipeline never guesses it):
#   MODEL_PROFILE=gpt-oss-20b sbatch deploy/slurm/vllm-server.slrm

set -euo pipefail

CONFIG_LLM="${CONFIG_LLM:?define CONFIG_LLM=path/to/llamea.json}"
CONFIG_GE="${CONFIG_GE:?define CONFIG_GE=path/to/ge.json}"
CONFIG_FINAL="${CONFIG_FINAL:?define CONFIG_FINAL=path/to/final-eval.json}"
LLM_OUTPUT="${LLM_OUTPUT:-results/llm-search}"
GE_OUTPUT="${GE_OUTPUT:-results/ge-search}"
FINAL_OUTPUT="${FINAL_OUTPUT:-results/final-eval}"
ARRAY_SIZE="${ARRAY_SIZE:-50}"
MODEL_PROFILE="${MODEL_PROFILE:-}"
if [ -n "$MODEL_PROFILE" ]; then
    vllm_job=$(MODEL_PROFILE="$MODEL_PROFILE" sbatch --parsable deploy/slurm/vllm-server.slrm)
    echo "vLLM server      : $vllm_job (profile $MODEL_PROFILE)"
    echo "note: persistent server - read its node from the job log, then re-run this pipeline with LLAMEA_SERVER_HOST=<node>" >&2
    exit 1
fi

llm_job=$(CONFIG="$CONFIG_LLM" OUTPUT="$LLM_OUTPUT" \
    LLAMEA_SERVER_HOST="${LLAMEA_SERVER_HOST:-}" \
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
