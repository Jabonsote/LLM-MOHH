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
#   bash deploy/slurm/submit-pipeline.sh ge-all   # GE search + GE final
#   bash deploy/slurm/submit-pipeline.sh llm-all  # LLaMEA search + LLaMEA final
#   bash deploy/slurm/submit-pipeline.sh all      # both complete pipelines
#   bash deploy/slurm/submit-pipeline.sh status    # my jobs right now
#
# Sizing (the point of this script):
#   - GE is ONE evolutionary process. Its candidate/instance MOEA evaluations
#     are distributed over two Ixachi nodes; no independent replicas are made.
#   - LLaMEA is ONE search process and ONE vLLM server. Its evaluation workers
#     use one or two CPU nodes through a shared LUSTRE queue; the GPU quota is not
#     multiplied by the number of nodes. Replicas give independent runs.
#   - The final evaluation is the big sweep: 31 repetitions x 5 solvers x
#     test instances x candidates independent cells. It is split into
#     balanced instance shards (final_shards.py), one node per shard, and
#     merged afterwards (merge_final_shards.py).
#
# Options (environment):
#   CONFIG_GE       GE search config (default configs/train-50-ge.json)
#   CONFIG_LLM      LLaMEA config (default configs/llamea/cluster-50-experiment.json)
#   CONFIG_FINAL    final-evaluation config (generated from the GE run if unset)
#   GE_SEEDS        single GE seed (default: seed in config)
#   GE_REPLICAS     must remain 1 in the single-run launcher
#   LLM_SEEDS       single LLaMEA seed (default: seed in config)
#   LLM_REPLICAS    must remain 1 in the single-run launcher
#   LLM_CPUS/LLM_WORKERS are retained for the single-node legacy script
#   LLM_MEM         memory per LLaMEA allocation (default: 96G)
#   NODES           retained for explicit final overrides (default 10)
#   SHARDS          final-evaluation shards/nodes (default 2)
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
CONFIG_GE="${CONFIG_GE:-configs/train-50-ge.json}"
CONFIG_LLM="${CONFIG_LLM:-configs/llamea/cluster-50-experiment.json}"
CONFIG_FINAL="${CONFIG_FINAL:-}"
GE_SEEDS="${GE_SEEDS:-}"
LLM_SEEDS="${LLM_SEEDS:-}"
NODES="${NODES:-10}"
GE_NODES="${GE_NODES:-2}"
GE_TASKS_PER_NODE="${GE_TASKS_PER_NODE:-52}"
GE_REPLICAS="${GE_REPLICAS:-1}"
LLM_NODES="${LLM_NODES:-2}"
LLM_TASKS_PER_NODE="${LLM_TASKS_PER_NODE:-25}"
LLM_REPLICAS="${LLM_REPLICAS:-1}"
LLM_CPUS="${LLM_CPUS:-52}"
LLM_WORKERS="${LLM_WORKERS:-50}"
LLM_MEM="${LLM_MEM:-96G}"
GPU_NODE="${GPU_NODE:-}"
GPU_EXCLUDE="${GPU_EXCLUDE:-graphos1}"
SHARDS="${SHARDS:-2}"
FINAL_NODES="${FINAL_NODES:-2}"
FINAL_TASKS_PER_NODE="${FINAL_TASKS_PER_NODE:-52}"
FINAL_INSTANCES="${FINAL_INSTANCES:-48}"
FINAL_REPS="${FINAL_REPS:-31}"
FINAL_SEED="${FINAL_SEED:-0}"
TIME_GE="${TIME_GE:-3-00:00:00}"
TIME_LLM="${TIME_LLM:-1-00:00:00}"
TIME_FINAL="${TIME_FINAL:-3-00:00:00}"
DRY_RUN="${DRY_RUN:-0}"
WAIT="${WAIT:-0}"
GE_OUTPUT="${GE_OUTPUT:-results/ge-search}"
LLM_OUTPUT="${LLM_OUTPUT:-results/llm-search}"
GE_FINAL_OUTPUT="${GE_FINAL_OUTPUT:-results/ge-final}"
LLM_FINAL_OUTPUT="${LLM_FINAL_OUTPUT:-results/llm-final}"
FINAL_OUTPUT="${FINAL_OUTPUT:-results/final-eval}"
ARTIFACT_DIRS="${ARTIFACT_DIRS:-}"

SUBMITTED=()
MONITOR_PATHS=()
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
    [ "$GE_REPLICAS" -eq 1 ] || mohh_die "GE uses one distributed scientific run; set GE_REPLICAS=1"
    local seed output
    seed="$(seeds "$GE_SEEDS" "$CONFIG_GE" 42)"
    output="$GE_OUTPUT/seed-$seed"
    submit "GE single run: $GE_NODES nodes x $GE_TASKS_PER_NODE processes" \
        --job-name="mohh-ge-$seed" \
        --nodes="$GE_NODES" \
        --ntasks-per-node="$GE_TASKS_PER_NODE" \
        --cpus-per-task=1 \
        --exclusive \
        --export=ALL,CONFIG="$CONFIG_GE",OUTPUT="$output",MOHH_SEED="$seed" \
        --time="$TIME_GE" \
        "$HERE/../slurm-cluster/ge-multinode.slrm"
    mohh_log "GE single distributed run submitted: $output"
    mohh_progress_watch "$output/progress.txt"
    MONITOR_PATHS+=("$MOHH/$output/progress.txt")
}

# --- LLaMEA search (GPU, vLLM served on the same node) ---------------------

submit_llm() {
    [ "$LLM_REPLICAS" -eq 1 ] || mohh_die "LLaMEA uses one distributed scientific run; set LLM_REPLICAS=1"
    case "$LLM_NODES" in
        1|2) ;;
        *) mohh_die "LLaMEA uses 1 or 2 CPU worker nodes per search (default 2)" ;;
    esac
    [ "$GPU_NODE" != "graphos1" ] || mohh_die "graphos1 is disabled for LLaMEA GPU jobs"
    local seed output queue_root worker_job coordinator_job
    seed="$(seeds "$LLM_SEEDS" "$CONFIG_LLM" 42)"
    if [ "${RESUME_IN_PLACE:-0}" = "1" ] && [ -n "${RESUME_FROM:-}" ]; then
        output="$LLM_OUTPUT"
    else
        output="$LLM_OUTPUT/seed-$seed"
    fi
    queue_root="$output/queue-${seed}-$(date '+%Y%m%d-%H%M%S')"
    if [ "$DRY_RUN" != "1" ]; then
        mkdir -p "$queue_root"
    fi

    # Two CPU-only Ixachi nodes supply the evaluation workers.  Keeping this
    # allocation separate from the GPU allocation avoids requesting one GPU
    # per node (--gres is per node in Slurm). This remains one scientific run:
    # CPU nodes evaluate different instances, never independent replicas.
    submit "LLaMEA evaluation workers: $LLM_NODES ixachi nodes x $LLM_TASKS_PER_NODE processes" \
        --job-name="mohh-llm-workers-$seed" \
        --partition=ixachi \
        --nodes="$LLM_NODES" \
        --ntasks-per-node="$LLM_TASKS_PER_NODE" \
        --cpus-per-task=1 \
        --ntasks="$((LLM_NODES * LLM_TASKS_PER_NODE))" \
        --export=ALL,QUEUE_ROOT="$queue_root",OUTPUT="$output" \
        --time="$TIME_LLM" \
        "$HERE/../slurm-cluster/llamea-workers.slrm"
    if [ "$DRY_RUN" = "1" ]; then
        worker_job=dry-run
    else
        worker_job="${SUBMITTED[${#SUBMITTED[@]}-1]}"
    fi

    # One GPU node hosts the sole vLLM server and sole LLaMEA coordinator.
    submit "LLaMEA coordinator: 1 gpu node, 1 GPU, $LLM_CPUS CPU cores" \
        --job-name="mohh-llamea-$seed" \
        --partition=gpu \
        --nodes=1 \
        --cpus-per-task="$LLM_CPUS" \
        --gres=gpu:1 \
        --exclusive \
        --mem="$LLM_MEM" \
        ${GPU_NODE:+--nodelist="$GPU_NODE"} \
        ${GPU_EXCLUDE:+--exclude="$GPU_EXCLUDE"} \
        --export=ALL,CONFIG="$CONFIG_LLM",OUTPUT="$output",QUEUE_ROOT="$queue_root",MOHH_SEED="$seed",MOHH_WORKERS="$((LLM_NODES * LLM_TASKS_PER_NODE))",MOHH_ALLOW_STALE_RESUME="${MOHH_ALLOW_STALE_RESUME:-0}",FINAL_EVAL=0 \
        --time="$TIME_LLM" \
        "$HERE/llamea-gpu.slrm"
    if [ "$DRY_RUN" = "1" ]; then
        coordinator_job=dry-run
    else
        coordinator_job="${SUBMITTED[${#SUBMITTED[@]}-1]}"
    fi
    mohh_log "LLaMEA single distributed run submitted: $output"
    mohh_log "  worker job: $worker_job"
    mohh_log "  coordinator job: $coordinator_job"
    mohh_log "  shared queue: $queue_root"
    mohh_progress_watch "$output/progress.txt"
    MONITOR_PATHS+=("$MOHH/$output/progress.txt")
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
    mohh_progress_watch "$FINAL_OUTPUT/progress.txt"
    MONITOR_PATHS+=("$MOHH/$FINAL_OUTPUT/progress.txt")
    mohh_log "  python scripts/analysis/merge_final_shards.py $FINAL_OUTPUT --out $FINAL_OUTPUT/benchmark"
    mohh_log "  python scripts/analysis/analyze_pofs.py $FINAL_OUTPUT/benchmark --out $FINAL_OUTPUT/analysis"
}

submit_dependent_final() {
    local build="$1" dependency="$2" search_output="$3" output="$4"
    local artifacts="$search_output"
    submit "${build} search -> final evaluation: ${FINAL_NODES} nodes" \
        --job-name="mohh-final-${build}" \
        --partition=ixachi \
        --nodes="$FINAL_NODES" \
        --ntasks-per-node=1 \
        --cpus-per-task="$FINAL_TASKS_PER_NODE" \
        --exclusive --mem=0 \
        --dependency="afterok:$dependency" \
        --export="ALL,OUTPUT=$output,BUILD_FINAL=$build,SEARCH_OUTPUT=$search_output,ARTIFACT_DIRS=$artifacts,FINAL_INSTANCES=$FINAL_INSTANCES,FINAL_REPS=$FINAL_REPS,FINAL_SEED=$FINAL_SEED,MERGE=1" \
        --time="$TIME_FINAL" \
        "$HERE/../slurm-cluster/final-multinode.slrm"
    mohh_progress_watch "$output/progress.txt"
    MONITOR_PATHS+=("$MOHH/$output/progress.txt")
}

# --- Dispatch --------------------------------------------------------------

case "$MODE" in
    ge) submit_ge ;;
    llm) submit_llm ;;
    ge-all)
        ge_seed="$(seeds "$GE_SEEDS" "$CONFIG_GE" 42)"
        submit_ge
        ge_job="${SUBMITTED[0]:-dry-run}"
        submit_dependent_final \
            ge \
            "$ge_job" \
            "$GE_OUTPUT/seed-$ge_seed" \
            "$GE_FINAL_OUTPUT/seed-$ge_seed"
        mohh_log "complete GE pipeline: search + final evaluation"
        ;;
    llm-all)
        llm_seed="$(seeds "$LLM_SEEDS" "$CONFIG_LLM" 42)"
        submit_llm
        llm_workers_job="${SUBMITTED[0]:-dry-run}"
        llm_coordinator_job="${SUBMITTED[1]:-dry-run}"
        submit_dependent_final \
            llm \
            "$llm_workers_job:$llm_coordinator_job" \
            "$LLM_OUTPUT/seed-$llm_seed" \
            "$LLM_FINAL_OUTPUT/seed-$llm_seed"
        mohh_log "complete LLaMEA pipeline: search + final evaluation"
        ;;
    final) submit_final ;;
    all)
        # Submit both searches and create one dependent final job per search.
        # final-multinode.slrm builds each final config only after its search
        # succeeds, so generated operator artifacts always exist first.
        ge_seed="$(seeds "$GE_SEEDS" "$CONFIG_GE" 42)"
        llm_seed="$(seeds "$LLM_SEEDS" "$CONFIG_LLM" 42)"
        submit_ge
        ge_job="${SUBMITTED[0]:-dry-run}"
        submit_llm
        llm_workers_job="${SUBMITTED[1]:-dry-run}"
        llm_coordinator_job="${SUBMITTED[2]:-dry-run}"
        submit_dependent_final \
            ge \
            "$ge_job" \
            "$GE_OUTPUT/seed-$ge_seed" \
            "$GE_FINAL_OUTPUT/seed-$ge_seed"
        submit_dependent_final \
            llm \
            "$llm_workers_job:$llm_coordinator_job" \
            "$LLM_OUTPUT/seed-$llm_seed" \
            "$LLM_FINAL_OUTPUT/seed-$llm_seed"
        mohh_log "complete pipeline: GE search + final, LLaMEA search + final"
        ;;
    status)
        squeue --user="$USER" --format='%.10i %.14j %.2t %.10M %.6D %.4C %R'
        ;;
    *)
        mohh_die "unknown mode '$MODE' (ge|llm|ge-all|llm-all|final|all|status)"
        ;;
esac

if [ "$DRY_RUN" != "1" ] && [ ${#SUBMITTED[@]} -gt 0 ]; then
    mohh_log "submitted ${#SUBMITTED[@]} job(s): ${SUBMITTED[*]}"
    mohh_log "submission log: $LOG_FILE"
    mohh_monitor_watch "$(IFS=,; echo "${SUBMITTED[*]}")" "${MONITOR_PATHS[@]}"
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
