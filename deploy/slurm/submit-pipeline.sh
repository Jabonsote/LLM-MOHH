#!/bin/bash
#
# One launcher for every ixachi job of this project: it sizes each job from
# the cluster it is running on, logs the exact submission, and never anchors
# to a fixed core count.
#
# Usage (login node):
#   bash deploy/slurm/submit-pipeline.sh ge        # GE search
#   bash deploy/slurm/submit-pipeline.sh llm       # LLaMEA search (vLLM + search, GPU)
#   bash deploy/slurm/submit-pipeline.sh final     # final evaluation, sharded
#   bash deploy/slurm/submit-pipeline.sh all       # searches chained into the final
#   bash deploy/slurm/submit-pipeline.sh status    # my jobs right now
#
# Sizing (the point of this script):
#   - One search = ONE node. A GE generation is 50 candidates x 100 instances
#     = 5000 independent MOEA tasks, but they feed a single evolutionary
#     process: one node with all its cores saturates it. Asking 5000 cores is
#     neither possible nor useful. More search capacity = more replicas
#     (independent jobs, each with a different MOHH_SEED), one node each.
#   - A LLaMEA generation is 1 operator x 100 instances: the LLM proposes one
#     operator per iteration and only its 100 evaluations run in parallel.
#     One GPU node is enough; replicas give independent runs.
#   - The final evaluation is the big sweep: 31 repetitions x 5 solvers x
#     test instances x candidates independent cells. It is split into
#     balanced instance shards (final_shards.py), one node per shard, and
#     merged afterwards (merge_final_shards.py).
#
# Options (environment):
#   CONFIG_GE       GE search config (default configs/train-100-ge.json)
#   CONFIG_LLM      LLaMEA config (default configs/llamea/cluster-100-experiment.json)
#   CONFIG_FINAL    final-evaluation config (generated from the GE run if unset)
#   GE_SEEDS        space-separated seeds, one replica per seed
#   GE_REPLICAS     GE replicas when GE_SEEDS is unset (default: NODES)
#   LLM_SEEDS       space-separated seeds, one replica per seed
#   LLM_REPLICAS    LLaMEA GPU replicas when LLM_SEEDS is unset (default: 2)
#   LLM_CPUS        CPUs per LLaMEA GPU replica (default: 52)
#   LLM_WORKERS     evaluation workers per LLaMEA replica (default: 50)
#   LLM_MEM         memory per LLaMEA GPU replica (default: 96G)
#   NODES           ixachi nodes used by GE replicas/final shards (default 10)
#   SHARDS          final-evaluation shards (default NODES)
#   TIME_GE, TIME_LLM, TIME_FINAL   SLURM time limits
#   DRY_RUN=1       print the sbatch commands without submitting
#   WAIT=1          wait for every submitted job and tail its log
#
# Everything runs through the cluster modules and the project .conda-env
# (see docs/CLUSTER.md); results are written under results/ with a
# provenance record per run.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/lib/ixachi.sh"

if [ -n "${SLURM_JOB_ID:-}" ]; then
    mohh_die "this launcher submits jobs; run it on the login node, not inside a job"
fi

MOHH="$(cd "$HERE/../.." && pwd)"
cd "$MOHH"
mkdir -p logs results

# The launcher itself needs Python (seeds, shard splitting, config builders).
# On ixachi that means loading the module/environment first; on a developer
# machine an existing interpreter is used as-is.
if command -v module >/dev/null 2>&1; then
    mohh_activate
fi
PYTHON="$(command -v python || command -v python3)" \
    || mohh_die "no python interpreter; load the cluster module first"

MODE="${1:-all}"
CONFIG_GE="${CONFIG_GE:-configs/train-100-ge.json}"
CONFIG_LLM="${CONFIG_LLM:-configs/llamea/cluster-100-experiment.json}"
CONFIG_FINAL="${CONFIG_FINAL:-}"
GE_SEEDS="${GE_SEEDS:-}"
LLM_SEEDS="${LLM_SEEDS:-}"
NODES="${NODES:-10}"
GE_REPLICAS="${GE_REPLICAS:-$NODES}"
LLM_REPLICAS="${LLM_REPLICAS:-2}"
LLM_CPUS="${LLM_CPUS:-52}"
LLM_WORKERS="${LLM_WORKERS:-50}"
LLM_MEM="${LLM_MEM:-96G}"
SHARDS="${SHARDS:-$NODES}"
TIME_GE="${TIME_GE:-3-00:00:00}"
TIME_LLM="${TIME_LLM:-1-00:00:00}"
TIME_FINAL="${TIME_FINAL:-3-00:00:00}"
DRY_RUN="${DRY_RUN:-0}"
WAIT="${WAIT:-0}"
GE_OUTPUT="${GE_OUTPUT:-results/ge-search}"
LLM_OUTPUT="${LLM_OUTPUT:-results/llm-search}"
FINAL_OUTPUT="${FINAL_OUTPUT:-results/final-eval}"
ARTIFACT_DIRS="${ARTIFACT_DIRS:-}"

SUBMITTED=()
LOG_FILE="logs/submissions-$(date '+%Y%m%d-%H%M%S').log"

record() {
    # Log the exact command and its job id: reproducibility starts here.
    printf '%s\n' "$*" | tee -a "$LOG_FILE"
}

submit() {
    # submit <description> <sbatch args...>
    local description="$1"
    shift
    local command=(sbatch --parsable "$@")
    if [ "$DRY_RUN" = "1" ]; then
        record "DRY-RUN $description: ${command[*]}"
        return 0
    fi
    local job
    job="$("${command[@]}")"
    SUBMITTED+=("$job")
    record "$description: job $job"
}

seeds() {
    # seeds <explicit-list> <config-path> <config-seed> -> one seed per replica
    local explicit="$1" config="$2" fallback="$3"
    if [ -n "$explicit" ]; then
        printf '%s\n' $explicit
        return
    fi
    "$PYTHON" - "$config" "$fallback" <<'PY'
import json
import sys

try:
    seed = json.loads(open(sys.argv[1], encoding="utf-8").read()).get("seed", int(sys.argv[2]))
except (OSError, ValueError):
    seed = int(sys.argv[2])
print(seed)
PY
}

# --- GE search -------------------------------------------------------------

submit_ge() {
    mohh_log "GE search: config $CONFIG_GE"
    local seed index=0 base_seed
    if [ -n "$GE_SEEDS" ]; then
        GE_RUN_SEEDS="$(seeds "$GE_SEEDS" "$CONFIG_GE" 42)"
    else
        base_seed="$(seeds "" "$CONFIG_GE" 42)"
        GE_RUN_SEEDS=""
        for ((replica = 0; replica < GE_REPLICAS; replica++)); do
            GE_RUN_SEEDS+="${GE_RUN_SEEDS:+$'\n'}$((base_seed + replica))"
        done
    fi
    while IFS= read -r seed; do
        local output="$GE_OUTPUT/seed-$seed"
        submit "GE replica seed=$seed -> $output" \
            --job-name="mohh-ge-$seed" \
            --export=ALL,CONFIG="$CONFIG_GE",OUTPUT="$output",MOHH_SEED="$seed" \
            --time="$TIME_GE" \
            "$HERE/ge-search.slrm"
        index=$((index + 1))
    done <<< "$GE_RUN_SEEDS"
    mohh_log "GE replicas submitted: $index (one full ixachi node each)"
}

# --- LLaMEA search (GPU, vLLM served on the same node) ---------------------

submit_llm() {
    mohh_log "LLaMEA search: config $CONFIG_LLM"
    local seed index=0 base_seed
    if [ -n "$LLM_SEEDS" ]; then
        LLM_RUN_SEEDS="$(seeds "$LLM_SEEDS" "$CONFIG_LLM" 42)"
    else
        base_seed="$(seeds "" "$CONFIG_LLM" 42)"
        LLM_RUN_SEEDS=""
        for ((replica = 0; replica < LLM_REPLICAS; replica++)); do
            LLM_RUN_SEEDS+="${LLM_RUN_SEEDS:+$'\n'}$((base_seed + replica))"
        done
    fi
    while IFS= read -r seed; do
        local output="$LLM_OUTPUT/seed-$seed"
        submit "LLaMEA replica seed=$seed -> $output" \
            --job-name="mohh-llamea-$seed" \
            --nodes=1 \
            --cpus-per-task="$LLM_CPUS" \
            --gres=gpu:1 \
            --exclusive \
            --mem="$LLM_MEM" \
            --export=ALL,CONFIG="$CONFIG_LLM",OUTPUT="$output",MOHH_SEED="$seed",MOHH_WORKERS="$LLM_WORKERS",FINAL_EVAL=0 \
            --time="$TIME_LLM" \
            "$HERE/llamea-gpu.slrm"
        index=$((index + 1))
    done <<< "$LLM_RUN_SEEDS"
    mohh_log "LLaMEA replicas submitted: $index (one GPU node each)"
}

# --- Final evaluation ------------------------------------------------------

prepare_final_config() {
    # Use CONFIG_FINAL when given; otherwise derive it from the finished GE run.
    if [ -n "$CONFIG_FINAL" ] && [ -f "$CONFIG_FINAL" ]; then
        echo "$CONFIG_FINAL"
        return
    fi
    local ge_run
    ge_run="$(find "$GE_OUTPUT" -name run.json -printf '%h\n' 2>/dev/null | sort | tail -1)"
    [ -n "$ge_run" ] || mohh_die "define CONFIG_FINAL or finish a GE run under $GE_OUTPUT first"
    CONFIG_FINAL="$FINAL_OUTPUT/final.json"
    mkdir -p "$FINAL_OUTPUT"
    mohh_log "building final config from $ge_run"
    "$PYTHON" scripts/analysis/final_ge_config.py "$ge_run" --output "$CONFIG_FINAL" \
        --workers 0
    echo "$CONFIG_FINAL"
}

submit_final() {
    # submit_final [dependency-job-ids]
    local dependency="${1:-}"
    local config
    config="$(prepare_final_config)"
    local shard_dir="$FINAL_OUTPUT/shards"
    mohh_log "splitting $config into $SHARDS balanced shards"
    "$PYTHON" scripts/analysis/final_shards.py "$config" --shards "$SHARDS" \
        --out-dir "$shard_dir"
    if [ -z "$ARTIFACT_DIRS" ]; then
        for directory in "$GE_OUTPUT" "$LLM_OUTPUT"; do
            [ -d "$directory" ] && ARTIFACT_DIRS+="$directory "
        done
    fi
    local extra=()
    [ -n "$dependency" ] && extra+=(--dependency="afterok:$dependency")
    submit "Final evaluation array: $SHARDS shards (one node each)" \
        "${extra[@]}" \
        --job-name=mohh-final \
        --array="0-$((SHARDS - 1))" \
        --export=ALL,CONFIG_DIR="$shard_dir",OUTPUT="$FINAL_OUTPUT",ARTIFACT_DIRS="$ARTIFACT_DIRS" \
        --time="$TIME_FINAL" \
        "$HERE/final-evaluation.slrm"
    mohh_log "after the array finishes:"
    mohh_log "  python scripts/analysis/merge_final_shards.py $FINAL_OUTPUT --out $FINAL_OUTPUT/merged"
    mohh_log "  python scripts/analysis/analyze_pofs.py $FINAL_OUTPUT/merged --out $FINAL_OUTPUT/analysis"
}

# --- Dispatch --------------------------------------------------------------

case "$MODE" in
    ge) submit_ge ;;
    llm) submit_llm ;;
    final) submit_final ;;
    all)
        # Searches first. The final evaluation is chained only when its config
        # already exists (it is derived from a finished search otherwise).
        submit_ge
        submit_llm
        if [ -n "$CONFIG_FINAL" ] && [ -f "$CONFIG_FINAL" ]; then
            chain=""
            for job in "${SUBMITTED[@]}"; do
                chain+="${chain:+:}$job"
            done
            mohh_log "chaining the final evaluation after: $chain"
            submit_final "$chain"
        else
            mohh_log "no CONFIG_FINAL yet: after the searches finish, run"
            mohh_log "  bash deploy/slurm/submit-pipeline.sh final"
        fi
        ;;
    status)
        squeue --user="$USER" --format='%.10i %.14j %.2t %.10M %.6D %.4C %R'
        ;;
    *)
        mohh_die "unknown mode '$MODE' (ge|llm|final|all|status)"
        ;;
esac

if [ "$DRY_RUN" != "1" ] && [ ${#SUBMITTED[@]} -gt 0 ]; then
    mohh_log "submitted ${#SUBMITTED[@]} job(s): ${SUBMITTED[*]}"
    mohh_log "submission log: $LOG_FILE"
    if [ "$WAIT" = "1" ]; then
        for job in "${SUBMITTED[@]}"; do
            mohh_log "waiting for job $job"
            while squeue -h -j "$job" 2>/dev/null | grep -q .; do
                sleep 60
            done
            tail -n 40 "logs/mohh-"*"-${job}.out" 2>/dev/null || true
            tail -n 20 "logs/mohh-"*"-${job}.err" 2>/dev/null || true
        done
    fi
fi
