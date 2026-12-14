#!/bin/bash
# One-command smoke pipelines. Each mode is one scientific search (no replicas)
# followed by a dependent three-repetition final evaluation and raw/normalized
# report generation.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
source "$HERE/lib/ixachi.sh"
cd "$ROOT"
mkdir -p logs results/smoke

MODE="${1:-}"
DRY_RUN="${DRY_RUN:-0}"
SMOKE_NODES="${SMOKE_NODES:-2}"
SMOKE_TASKS_PER_NODE="${SMOKE_TASKS_PER_NODE:-52}"
SMOKE_TIME="${SMOKE_TIME:-1-00:00:00}"
SMOKE_OUTPUT="${SMOKE_OUTPUT:-results/smoke/$MODE}"
FINAL_OUTPUT_REQUESTED="${FINAL_OUTPUT:-}"

die() { printf 'ERROR: %s\n' "$*" >&2; exit 2; }
record() { printf '%s\n' "$*" | tee -a "$LOG_FILE"; }

[ "$MODE" = ge ] || [ "$MODE" = llm ] || die "usage: $0 ge|llm"
LOG_FILE="logs/submissions-smoke-$(date '+%Y%m%d-%H%M%S').log"

next_available_path() {
    local base="$1" candidate="$1" suffix=1
    while [ -e "$candidate" ]; do
        candidate="${base}-${suffix}"
        suffix=$((suffix + 1))
    done
    printf '%s\n' "$candidate"
}

if [ "$DRY_RUN" != 1 ]; then
    original_smoke_output="$SMOKE_OUTPUT"
    SMOKE_OUTPUT="$(next_available_path "$SMOKE_OUTPUT")"
    if [ -n "$FINAL_OUTPUT_REQUESTED" ]; then
        FINAL_OUTPUT="$(next_available_path "$FINAL_OUTPUT_REQUESTED")"
    else
        FINAL_OUTPUT="$SMOKE_OUTPUT/final-evaluation"
    fi
else
    FINAL_OUTPUT="${FINAL_OUTPUT_REQUESTED:-$SMOKE_OUTPUT/final-evaluation}"
fi

submit() {
    local description="$1"; shift
    local command=(sbatch --parsable "$@")
    if [ "$DRY_RUN" = 1 ]; then
        record "DRY-RUN $description: ${command[*]}" >&2
        printf '%s\n' dry-run
    else
        local job; job="$("${command[@]}")"
        record "$description: job $job" >&2
        printf '%s\n' "$job"
    fi
}

final_job() {
    local dependency="$1"
    local build="$2"
    local config=""
    local export_vars="ALL,OUTPUT=$FINAL_OUTPUT,BUILD_FINAL=$build,SEARCH_OUTPUT=$SMOKE_OUTPUT/search,ARTIFACT_DIRS=$SMOKE_OUTPUT/search,MERGE=1"
    export_vars+=",FINAL_INSTANCES=3,FINAL_REPS=3"
    [ "$DRY_RUN" = 1 ] || mkdir -p "$FINAL_OUTPUT"
    submit "smoke final ($build): $SMOKE_NODES nodes x $SMOKE_TASKS_PER_NODE cores" \
        --job-name="mohh-smoke-final-$build" \
        --partition=ixachi \
        --nodes="$SMOKE_NODES" \
        --ntasks-per-node=1 \
        --cpus-per-task="$SMOKE_TASKS_PER_NODE" \
        --exclusive --mem=0 --time="$SMOKE_TIME" \
        --dependency="afterok:$dependency" \
        --export="$export_vars" \
        "$HERE/final-multinode.slrm"
}

case "$MODE" in
    ge)
        output="$SMOKE_OUTPUT/search"
        search_job="$(submit 'GE smoke search: one run' \
            --job-name=mohh-smoke-ge \
            --partition=ixachi --nodes="$SMOKE_NODES" \
            --ntasks-per-node="$SMOKE_TASKS_PER_NODE" --cpus-per-task=1 \
            --exclusive --mem=0 --time="$SMOKE_TIME" \
            --export="ALL,CONFIG=configs/smoke-ge-3x10.json,OUTPUT=$output,MOHH_SEED=42" \
            "$HERE/ge-multinode.slrm")"
        final_job "$search_job" ge >/dev/null
        record "GE smoke pipeline: search -> final evaluation -> reports"
        ;;
    llm)
        output="$SMOKE_OUTPUT/search"
        queue="$SMOKE_OUTPUT/queue-42-$(date '+%Y%m%d-%H%M%S')"
        worker_job="$(submit 'LLaMEA smoke workers: two CPU nodes' \
            --job-name=mohh-smoke-llm-workers --partition=ixachi --nodes="$SMOKE_NODES" \
            --ntasks-per-node="$SMOKE_TASKS_PER_NODE" --cpus-per-task=1 \
            --exclusive --mem=0 --time="$SMOKE_TIME" \
            --export="ALL,QUEUE_ROOT=$queue,OUTPUT=$output" \
            "$HERE/llamea-workers.slrm")"
        coordinator_job="$(submit 'LLaMEA smoke coordinator: one GPU node' \
            --job-name=mohh-smoke-llm --partition=gpu --nodes=1 \
            --cpus-per-task="$SMOKE_TASKS_PER_NODE" --gres=gpu:1 \
            --exclusive --mem=96G --time="$SMOKE_TIME" \
            --export="ALL,CONFIG=configs/validation/smoke-llamea-3x30.json,OUTPUT=$output,QUEUE_ROOT=$queue,MOHH_SEED=42,MOHH_WORKERS=$((SMOKE_NODES * SMOKE_TASKS_PER_NODE)),GPU_MEM_UTIL=0.9,MAX_MODEL_LEN=16384,FINAL_EVAL=0" \
            "$ROOT/deploy/slurm/llamea-gpu.slrm")"
        dependency="$worker_job:$coordinator_job"
        final_job "$dependency" llm >/dev/null
        record "LLaMEA smoke pipeline: search -> final evaluation -> reports"
        ;;
esac

if [ "$DRY_RUN" != 1 ] && [ "$SMOKE_OUTPUT" != "$original_smoke_output" ]; then
    record "existing output detected; allocated: $SMOKE_OUTPUT"
fi

if [ "$DRY_RUN" = 1 ]; then
    record "dry run: no jobs submitted"
else
    record "submission log: $LOG_FILE"
fi
