#!/bin/bash
#
# Launcher for the distributed GE jobs of deploy/slurm-cluster. It sizes the
# job from the cluster it runs on, logs the exact sbatch command under logs/
# and never anchors to a fixed core count.
#
# Usage (login node):
#   bash deploy/slurm-cluster/submit-ge.sh ge [NODES]
#       One GE run spread over NODES nodes (default 2). This mode never
#       creates independent replicas.
#   bash deploy/slurm-cluster/submit-ge.sh replica [SLOTS] [REPLICAS]
#       REPLICAS independent single-node replicas (array tasks), at most
#       SLOTS running at once, one whole node each.
#   bash deploy/slurm-cluster/submit-ge.sh status
#       My jobs right now.
#
# Options (environment):
#   CONFIG          GE config (default configs/train-50-ge.json)
#   OUTPUT          results root (default results/ge-multi or results/ge-replicas)
#   TASKS_PER_NODE  tasks per node for `ge` (default 52 on ixachi)
#   NODE_CORES      cores per node; read from sinfo when unset
#   PARTITION       SLURM partition (default ixachi)
#   TIME_GE         time limit (default 3-00:00:00)
#   SEED            first seed (default: config seed for `ge`, 0 for `replica`)
#   DRY_RUN=1       print the sbatch commands without submitting
#
# Everything runs through the cluster modules and the project .conda-env
# (see docs/CLUSTER.md); each job writes a provenance record next to results.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/lib/ixachi.sh"

if [ -n "${SLURM_JOB_ID:-}" ]; then
    mohh_die "this launcher submits jobs; run it on the login node, not inside a job"
fi

MOHH="$(cd "$HERE/../.." && pwd)"
cd "$MOHH"
mkdir -p logs

MODE="${1:-ge}"
NODES="${2:-${NODES:-2}}"
REPLICAS="${3:-${REPLICAS:-1}}"
CONFIG="${CONFIG:-configs/train-50-ge.json}"
OUTPUT_MULTI="${OUTPUT_MULTI:-results/ge-multi}"
OUTPUT_REPLICA="${OUTPUT_REPLICA:-results/ge-replicas}"
TASKS_PER_NODE="${TASKS_PER_NODE:-52}"
PARTITION="${PARTITION:-ixachi}"
TIME_GE="${TIME_GE:-3-00:00:00}"
SEED="${SEED:-}"
DRY_RUN="${DRY_RUN:-0}"
LAST_JOB=""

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
        record "DRY-RUN $description"
        record "  ${command[*]}"
        return 0
    fi
    local job
    job="$("${command[@]}")"
    LAST_JOB="$job"
    record "$description: job $job"
}

node_cores() {
    # Cores of one node of the partition, never hardcoded: NODE_CORES wins,
    # then sinfo on the login node, then this machine's CPU count.
    if [ -n "${NODE_CORES:-}" ]; then
        echo "$NODE_CORES"
        return
    fi
    local cores=""
    if command -v sinfo >/dev/null 2>&1; then
        cores="$(sinfo -h -p "$PARTITION" -o '%c' 2>/dev/null | sort -n | tail -1 || true)"
    fi
    if [ -z "$cores" ] || [ "$cores" -lt 1 ] 2>/dev/null; then
        cores="$(nproc 2>/dev/null || echo 1)"
        mohh_log "sinfo unavailable: sizing from nproc ($cores cores)" >&2
    fi
    echo "$cores"
}

config_seed() {
    # Seed stored in the GE config, 0 when it cannot be read.
    python - "$CONFIG" <<'PY' 2>/dev/null || echo 0
import json
import sys

print(int(json.loads(open(sys.argv[1], encoding="utf-8").read()).get("seed", 0)))
PY
}

monitor_commands() {
    local output="$1" job_name="$2"
    mohh_log "monitor:"
    mohh_log "  squeue -u \$USER -n $job_name"
    mohh_log "  sacct -j <jobid> --format=JobID,State,Elapsed,AllocNodes,AllocCPUS"
    mohh_log "  tail -f \$(ls -t logs/${job_name}-*.out | head -1)"
    mohh_log "  results under: $output"
}

# --- Distributed GE (one run over several nodes) ----------------------------

submit_ge() {
    local cores per_task tasks
    cores="$(node_cores)"
    per_task=$(( cores / TASKS_PER_NODE ))
    [ "$per_task" -ge 1 ] || mohh_die "TASKS_PER_NODE=$TASKS_PER_NODE does not fit in $cores cores"
    tasks=$(( NODES * TASKS_PER_NODE ))
    local first_seed="${SEED:-$(config_seed)}"
    mohh_log "GE multi-node: config $CONFIG"
    mohh_log "  $NODES node(s) x $TASKS_PER_NODE task(s) = $tasks task(s), $per_task core(s)/task"
    [ "$REPLICAS" -eq 1 ] || mohh_die "GE distributed mode is one scientific run; use replica mode explicitly for independent runs"
    local output="$OUTPUT_MULTI"
    [ "$DRY_RUN" = "1" ] || mkdir -p "$output"
    submit "GE single run, $NODES node(s), $tasks evaluation processes" \
        --job-name=mohh-ge-multi \
        --partition="$PARTITION" \
        --nodes="$NODES" \
        --ntasks="$tasks" \
        --ntasks-per-node="$TASKS_PER_NODE" \
        --cpus-per-task="$per_task" \
        --export=ALL,CONFIG="$CONFIG",OUTPUT="$output",MOHH_SEED="$first_seed" \
        --time="$TIME_GE" \
        "$HERE/ge-multinode.slrm"
    monitor_commands "$output" mohh-ge-multi
    mohh_monitor_watch "$LAST_JOB" "$MOHH/$output/progress.txt"
}

# --- Independent replicas (one node each) ----------------------------------

submit_replica() {
    local slots="$1" cores throttle
    cores="$(node_cores)"
    local first_seed="${SEED:-0}"
    # Throttle the array only when there are more replicas than slots.
    throttle="$(( REPLICAS - 1 ))"
    [ "$slots" -lt "$REPLICAS" ] && throttle+="%$slots"
    mohh_log "GE replicas: config $CONFIG"
    mohh_log "  $REPLICAS replica(s), at most $slots running, $cores core(s) each"
    local output="$OUTPUT_REPLICA"
    [ "$DRY_RUN" = "1" ] || mkdir -p "$output"
    submit "GE replicas array 0-$throttle, one node each" \
        --job-name=mohh-ge-replica \
        --partition="$PARTITION" \
        --array="0-$throttle" \
        --nodes=1 \
        --cpus-per-task="$cores" \
        --export=ALL,CONFIG="$CONFIG",OUTPUT="$output",SEED_BASE="$first_seed" \
        --time="$TIME_GE" \
        "$HERE/ge-node.slrm"
    monitor_commands "$output" mohh-ge-replica
    mohh_log "progress  : $MOHH/$output/seed-*/progress.txt"
    mohh_log "watch     : watch -n 4 'for p in $MOHH/$output/seed-*/progress.txt; do echo ==== \$p; cat \"\$p\"; done'"
}

# --- Dispatch --------------------------------------------------------------

case "$MODE" in
    ge) submit_ge ;;
    replica) submit_replica "$NODES" ;;
    status)
        squeue --user="$USER" --format='%.10i %.18j %.2t %.10M %.6D %.5C %R' \
            || mohh_die "squeue not available (run on the cluster login node)"
        ;;
    *)
        mohh_die "unknown mode '$MODE' (ge|replica|status)"
        ;;
esac

if [ "$DRY_RUN" = "1" ]; then
    mohh_log "dry run: nothing submitted"
else
    mohh_log "submission log: $LOG_FILE"
fi
