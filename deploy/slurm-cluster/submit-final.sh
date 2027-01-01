#!/bin/bash
#
# Launcher for the multi-node final evaluation (deploy/slurm-cluster/
# final-multinode.slrm): ONE job with dynamically claimed shards. It sizes the
# job from the cluster it runs on, logs the exact sbatch command under logs/
# and never anchors to a fixed core count.
#
# Usage (login node):
#   bash deploy/slurm-cluster/submit-final.sh
#
#   DRY_RUN=1 ...   print the sbatch command without submitting
#   bash deploy/slurm-cluster/submit-final.sh status   # my jobs right now
#
# Options (environment):
#   CONFIG          final-evaluation config; generated from ARTIFACT_DIRS when omitted
#   OUTPUT          results root (default: results/ge-final-<timestamp>)
#   ARTIFACT_DIRS   space-separated GE/LLaMEA run dirs (or catalog labels)
#   NODES           allocated nodes (default 2, capped by sinfo)
#   TASKS_PER_NODE  concurrent shard workers per node (default: all node cores)
#   SHARD_COUNT     total shards (default twice the worker count)
#   MERGE           1 = merge the shards at the end of the job (default 1)
#   ANALYSIS_GROUPING moea-benchmark (default) or design experiment cohort
#   RESUME          1 = reuse completed cells under OUTPUT (default 1)
#   MAX_CELL_RESTARTS retry incomplete/failed worker waves (default 3)
#   FINAL_METHOD    ge or llm (default ge)
#   BUILD_FINAL     1 = build the final config automatically (default 1)
#   FINAL_INSTANCES final instance count when building automatically (default 48)
#   FINAL_REPS     final repetition count when building automatically (default 31)
#   SHARD_DIR       shard directory (default $OUTPUT/shards)
#   MERGED_OUT      benchmark tree (default $OUTPUT/benchmark)
#   NODE_CORES      cores per node; read from sinfo when unset
#   PARTITION       SLURM partition (default ixachi)
#   TIME_FINAL      time limit (default 30-00:00:00 = ixachi maximum)
#   DRY_RUN=1       print the sbatch command without submitting
#
# The default job partitions individual cells across all Slurm processes. Set
# CELL_SHARDING=0 only for the legacy instance-shard mode.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/lib/ixachi.sh"

if [ -n "${SLURM_JOB_ID:-}" ]; then
    mohh_die "this launcher submits jobs; run it on the login node, not inside a job"
fi

MOHH="$(cd "$HERE/../.." && pwd)"
cd "$MOHH"
mkdir -p logs

MODE="${1:-final}"
NODES="${NODES:-2}"
TASKS_PER_NODE="${TASKS_PER_NODE:-}"
SHARD_COUNT="${SHARD_COUNT:-}"
CELL_SHARDING="${CELL_SHARDING:-1}"
FINAL_METHOD="${FINAL_METHOD:-ge}"
case "$FINAL_METHOD" in
    ge|llm) ;;
    *) mohh_die "FINAL_METHOD must be ge or llm" ;;
esac
ANALYSIS_GROUPING="${ANALYSIS_GROUPING:-moea-benchmark}"
case "$ANALYSIS_GROUPING" in
    design|moea-benchmark) ;;
    *) mohh_die "ANALYSIS_GROUPING must be design or moea-benchmark" ;;
esac
OUTPUT="${OUTPUT:-results/${FINAL_METHOD}-final-$(date '+%Y%m%d-%H%M%S')}"
CONFIG="${CONFIG:-}"
ARTIFACT_DIRS="${ARTIFACT_DIRS:-}"
SEARCH_OUTPUT="${SEARCH_OUTPUT:-}"
MERGE="${MERGE:-1}"
RESUME="${RESUME:-1}"
MAX_CELL_RESTARTS="${MAX_CELL_RESTARTS:-3}"
BUILD_FINAL="${BUILD_FINAL:-1}"
FINAL_INSTANCES="${FINAL_INSTANCES:-48}"
FINAL_REPS="${FINAL_REPS:-31}"
SHARD_DIR="${SHARD_DIR:-}"
MERGED_OUT="${MERGED_OUT:-}"
PARTITION="${PARTITION:-ixachi}"
TIME_FINAL="${TIME_FINAL:-30-00:00:00}"
DRY_RUN="${DRY_RUN:-0}"
JOB_SCRIPT="${JOB_SCRIPT:-$HERE/final-multinode.slrm}"

LOG_FILE="logs/submissions-$(date '+%Y%m%d-%H%M%S').log"

record() {
    # Log the exact command and its job id: reproducibility starts here.
    printf '%s\n' "$*" | tee -a "$LOG_FILE"
}

render() {
    # Re-runnable form of a command: quote only the arguments that need it
    # (ARTIFACT_DIRS is a space-separated list, so it stays one argument).
    local argument out=""
    for argument in "$@"; do
        case "$argument" in
            *[[:space:]]*) out+="\"$argument\" " ;;
            *) out+="$argument " ;;
        esac
    done
    printf '%s\n' "${out% }"
}

node_cores() {
    # Cores per node of the partition, never hardcoded: NODE_CORES wins, then
    # sinfo on the login node, then this machine's CPU count.
    if [ -n "${NODE_CORES:-}" ]; then
        echo "$NODE_CORES"
        return
    fi
    local cores=""
    if command -v sinfo >/dev/null 2>&1; then
        cores="$(sinfo -h -p "$PARTITION" -o '%c' 2>/dev/null | sort -n | tail -1 || true)"
    fi
    # Slurm may suffix the CPU count with '+' when the node has more CPUs
    # than the displayed value; sbatch requires the numeric part only.
    cores="${cores%%+*}"
    if [ -z "$cores" ] || [ "$cores" -lt 1 ] 2>/dev/null; then
        cores="$(nproc 2>/dev/null || echo 1)"
        mohh_log "sinfo unavailable: sizing from nproc ($cores cores)" >&2
    fi
    echo "$cores"
}

partition_nodes() {
    # Nodes in the partition, so the job never asks for more than exists.
    if command -v sinfo >/dev/null 2>&1; then
        sinfo -h -p "$PARTITION" -o '%D' 2>/dev/null | head -1 || true
    fi
}

submit_final() {
    local cores available
    cores="$(node_cores)"
    TASKS_PER_NODE="${TASKS_PER_NODE:-$cores}"
    if [ "${TIME_FINAL^^}" = "UNLIMITED" ]; then
        local partition_limit=""
        if command -v sinfo >/dev/null 2>&1; then
            partition_limit="$(sinfo -h -p "$PARTITION" -o '%l' 2>/dev/null | head -1 || true)"
        fi
        if [ -n "$partition_limit" ] && [ "${partition_limit^^}" != "INFINITE" ]; then
            TIME_FINAL="$partition_limit"
            mohh_log "TIME_FINAL=UNLIMITED mapped to partition limit $TIME_FINAL"
        fi
    fi
    case "$CONFIG" in
        /*) ;;
        ?*) CONFIG="$MOHH/${CONFIG#./}" ;;
    esac
    case "$OUTPUT" in
        /*) ;;
        ?*) OUTPUT="$MOHH/${OUTPUT#./}" ;;
    esac
    case "$SHARD_DIR" in
        "") ;;
        /*) ;;
        ?*) SHARD_DIR="$MOHH/${SHARD_DIR#./}" ;;
    esac
    case "$MERGED_OUT" in
        "") ;;
        /*) ;;
        ?*) MERGED_OUT="$MOHH/${MERGED_OUT#./}" ;;
    esac
    if [ -z "$ARTIFACT_DIRS" ]; then
        if [ "$FINAL_METHOD" = "ge" ]; then
            SEARCH_OUTPUT="${SEARCH_OUTPUT:-$(ls -dt results/ge-search-*/seed-* results/ge-search 2>/dev/null | head -1 || true)}"
            [ -n "$SEARCH_OUTPUT" ] || mohh_die "no GE search found; set SEARCH_OUTPUT=<ge-search>/seed-*"
        else
            SEARCH_OUTPUT="${SEARCH_OUTPUT:-$(ls -dt results/llm-search/seed-* results/llm-search 2>/dev/null | head -1 || true)}"
            [ -n "$SEARCH_OUTPUT" ] || mohh_die "no LLaMEA search found; set SEARCH_OUTPUT=<llm-search>/seed-*"
        fi
        ARTIFACT_DIRS="$SEARCH_OUTPUT"
    fi
    if [ -n "$ARTIFACT_DIRS" ]; then
        local absolute_artifacts="" directory
        for directory in $ARTIFACT_DIRS; do
            if [ -d "$MOHH/$directory" ]; then
                absolute_artifacts+="$MOHH/$directory "
            else
                absolute_artifacts+="$directory "
            fi
        done
        ARTIFACT_DIRS="${absolute_artifacts% }"
    fi
    if [ -z "$CONFIG" ] && [ "$BUILD_FINAL" = "1" ]; then
        SEARCH_OUTPUT="${SEARCH_OUTPUT:-${ARTIFACT_DIRS%% *}}"
        [ -n "$SEARCH_OUTPUT" ] || mohh_die "BUILD_FINAL=1 requires ARTIFACT_DIRS or SEARCH_OUTPUT"
        mkdir -p "$OUTPUT"
        CONFIG="$OUTPUT/final.json"
        mohh_log "building final $FINAL_METHOD config from $SEARCH_OUTPUT"
        if [ "$FINAL_METHOD" = "ge" ]; then
            .conda-env/bin/python scripts/analysis/final_ge_config.py \
                "$SEARCH_OUTPUT" --output "$CONFIG" \
                --instances "$FINAL_INSTANCES" --repetitions "$FINAL_REPS" --workers 0
        else
            .conda-env/bin/python scripts/analysis/final_llm_vs_classics.py \
                "$SEARCH_OUTPUT" --output "$CONFIG" \
                --instances "$FINAL_INSTANCES" --repetitions "$FINAL_REPS" --workers 0
        fi
    fi
    available="$(partition_nodes)"
    if [ -n "$available" ] && [ "$available" -ge 1 ] 2>/dev/null && [ "$NODES" -gt "$available" ]; then
        mohh_log "NODES=$NODES capped to $available (nodes in partition $PARTITION)"
        NODES="$available"
    fi
    [ "$NODES" -ge 1 ] 2>/dev/null || mohh_die "NODES must be a positive integer (got '$NODES')"
    [ "$TASKS_PER_NODE" -ge 1 ] 2>/dev/null || mohh_die "TASKS_PER_NODE must be positive"
    local workers_total=$((NODES * TASKS_PER_NODE))
    SHARD_COUNT="${SHARD_COUNT:-$workers_total}"
    [ "$SHARD_COUNT" -ge "$workers_total" ] 2>/dev/null || mohh_die "SHARD_COUNT must cover all workers"
    [ -n "$OUTPUT" ] || mohh_die "define OUTPUT=<result root> (e.g. OUTPUT=results/final-eval)"
    [ -z "$CONFIG" ] || [ -f "$CONFIG" ] || mohh_die "configuration not found before sbatch: $CONFIG"
    [ -f "$JOB_SCRIPT" ] || mohh_die "job script not found: $JOB_SCRIPT"

    [[ "$MAX_CELL_RESTARTS" =~ ^[0-9]+$ ]] || mohh_die "MAX_CELL_RESTARTS must be a non-negative integer"
    local export_vars="ALL,OUTPUT=$OUTPUT,ARTIFACT_DIRS=$ARTIFACT_DIRS,MERGE=$MERGE,RESUME=$RESUME,ANALYSIS_GROUPING=$ANALYSIS_GROUPING,MAX_CELL_RESTARTS=$MAX_CELL_RESTARTS,BUILD_FINAL=$BUILD_FINAL,TASKS_PER_NODE=$TASKS_PER_NODE,SHARD_COUNT=$SHARD_COUNT,CELL_SHARDING=$CELL_SHARDING"
    [ -n "$CONFIG" ] && export_vars+=",CONFIG=$CONFIG"
    [ -n "$SHARD_DIR" ] && export_vars+=",SHARD_DIR=$SHARD_DIR"
    [ -n "$MERGED_OUT" ] && export_vars+=",MERGED_OUT=$MERGED_OUT"

    local cores_per_task=$((cores / TASKS_PER_NODE))
    [ "$cores_per_task" -ge 1 ] 2>/dev/null || mohh_die "TASKS_PER_NODE exceeds available cores"
    mohh_log "final evaluation: $NODES node(s) x $TASKS_PER_NODE worker(s)/node x $cores_per_task core(s)/worker, $SHARD_COUNT dynamic shards"
    mohh_log "  config    : ${CONFIG:-<none: shards must already exist>}"
    mohh_log "  output    : $OUTPUT"
    mohh_log "  artifacts : ${ARTIFACT_DIRS:-<none>}"
    mohh_log "  merge     : $MERGE"

    local command=(sbatch
        --parsable
        --job-name=mohh-final-multinode
        --partition="$PARTITION"
        --nodes="$NODES"
        --ntasks-per-node="$TASKS_PER_NODE"
        --cpus-per-task="$cores_per_task"
        --exclusive
        --mem=0
        --time="$TIME_FINAL"
        --export="$export_vars"
        "$JOB_SCRIPT"
    )
    if [ "$DRY_RUN" = "1" ]; then
        record "DRY-RUN final evaluation $NODES node(s)"
        record "  $(render "${command[@]}")"
        return 0
    fi
    local job
    job="$("${command[@]}")"
    record "final evaluation $NODES node(s): job $job"
    mohh_log "submitted: job $job"
    mohh_log "log       : logs/mohh-final-multinode-$job.out"
    mohh_log "monitor   :"
    mohh_log "  squeue -j $job"
    mohh_log "  sacct -j $job --format=JobID,State,Elapsed,AllocNodes,AllocCPUS"
    mohh_log "  tail -f \$(ls -t logs/mohh-final-multinode-*.out | head -1)"
    mohh_monitor_watch "$job" "$MOHH/$OUTPUT/progress.txt"
}

case "$MODE" in
    final) submit_final ;;
    status)
        squeue --user="$USER" --format='%.10i %.18j %.2t %.10M %.6D %.5C %R' \
            || mohh_die "squeue not available (run on the cluster login node)"
        ;;
    *)
        mohh_die "unknown mode '$MODE' (final|status)"
        ;;
esac

if [ "$DRY_RUN" = "1" ]; then
    mohh_log "dry run: nothing submitted"
else
    mohh_log "submission log: $LOG_FILE"
fi
