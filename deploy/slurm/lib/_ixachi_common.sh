#!/bin/bash
# Common, side-effect-free helpers shared by both Slurm launcher families.

mohh_log() {
    printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

mohh_die() {
    printf '[%s] ERROR: %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" >&2
    exit 1
}

mohh_progress_watch() {
    local path="$1"
    case "$path" in /*) ;; *) path="${SLURM_SUBMIT_DIR:-$PWD}/$path" ;; esac
    mohh_log "progress  : $path"
    mohh_log "watch     : watch -n 4 'cat \"$path\" 2>/dev/null || echo waiting-for-first-checkpoint'"
}

mohh_monitor_watch() {
    local jobs_csv="$1"
    shift
    local steps="" job path progress="" job_info=""
    IFS=',' read -r -a jobs <<< "$jobs_csv"
    for job in "${jobs[@]}"; do
        steps+="${job}.0,${job}.batch,"
        job_info+="scontrol show job $job | grep -E 'JobId=|AllocTRES=|Gres='; "
    done
    steps="${steps%,}"
    for path in "$@"; do
        progress+="echo ==== $path; tail -n 20 \"$path\" 2>/dev/null || echo waiting-for-progress; "
    done
    mohh_log "monitor   : watch -n 4 'squeue -j $jobs_csv; echo; sstat -j $steps --format=JobID,AveCPU,MaxRSS,TRESUsageInTot 2>/dev/null; echo; $job_info echo; $progress'"
}

mohh_single_thread_blas() {
    export OMP_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export MKL_NUM_THREADS=1
    export NUMEXPR_NUM_THREADS=1
}

if [ "${SLURM_DEBUG:-0}" = "1" ]; then
    set -x
fi
