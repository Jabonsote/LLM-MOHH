#!/bin/bash
#
# Shared helpers for the ixachi SLURM scripts: logging, job banner, resource
# sizing and environment activation. Sourced by every *.slrm and launcher in
# this directory; never executed on its own.
#
#   source "$(dirname "${BASH_SOURCE[0]}")/lib/ixachi.sh"
#
# ixachi hardware is read from the cluster, never hardcoded beyond the
# documented node shapes: nodo1-nodo8 have 52 cores (2 x 26-core Xeon Gold
# 5320), graphos1-graphos2 56 (2 x 28) and graphos3-graphos4 52 (2 x 26);
# graphos1 and graphos3 report 2 threads per core. Sizing derives from the
# allocation, so the same script runs on a laptop, a standard node or a big
# one.

# --- Logging ---------------------------------------------------------------
#
# Every stage prints timestamped lines to stdout (captured by SLURM's -o file)
# and errors to stderr (-e file). `bash -x` support stays available through
# SLURM_DEBUG=1, which turns on the shell trace inside the job.

mohh_log() {
    # One timestamped line per event, flushed immediately (PYTHONUNBUFFERED
    # covers Python; this covers the shell side).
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

mohh_banner() {
    # Print the job's identity and the resources SLURM actually granted, so
    # the log proves what was requested and what was received.
    mohh_log "host      : $(hostname)"
    mohh_log "job       : ${SLURM_JOB_ID:-local} (${SLURM_JOB_NAME:-manual})"
    mohh_log "nodes     : ${SLURM_JOB_NODELIST:-none}"
    mohh_log "cpus      : ${SLURM_CPUS_PER_TASK:-unset} per task, ${SLURM_NTASKS:-unset} tasks, ${SLURM_NNODES:-unset} nodes"
    mohh_log "partition : ${SLURM_JOB_PARTITION:-none}"
    mohh_log "memory    : ${SLURM_MEM_PER_NODE:-unset} MiB/node"
}

if [ "${SLURM_DEBUG:-0}" = "1" ]; then
    set -x
fi

# --- Environment -----------------------------------------------------------

# .conda-env lives inside the project on LUSTRE, so login and compute nodes
# see the same environment. Modules first, no uv/pip from $HOME.
mohh_activate() {
    command -v module >/dev/null 2>&1 \
        || mohh_die "'module' not available; run inside ixachi (login or compute node)"
    module load python/miniforge || mohh_die "could not load python/miniforge"
    eval "$(conda shell.bash hook)"
    local prefix="${CONDA_ENV:-${SLURM_SUBMIT_DIR:-$PWD}/.conda-env}"
    [ -x "$prefix/bin/python" ] \
        || mohh_die "environment missing at $prefix; run deploy/slurm/ixachi-setup-env.sh first"
    conda activate "$prefix"
    mohh_log "python    : $(command -v python) ($(python --version 2>&1))"
}

# One BLAS thread per worker: each worker is a process, so numpy/BLAS must not
# spawn threads of its own or the product exceeds the assigned cores.
mohh_single_thread_blas() {
    export OMP_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export MKL_NUM_THREADS=1
    export NUMEXPR_NUM_THREADS=1
}

# Fail early with a readable message when a job dependency is not installed
# in the active project environment. This must live in both Slurm helper
# copies because GPU jobs use deploy/slurm while cluster jobs use
# deploy/slurm-cluster.
mohh_require_python_module() {
    local module_name="$1" hint="${2:-}"
    if python - "$module_name" <<'PY' 2>/dev/null
import importlib.util
import sys

try:
    found = importlib.util.find_spec(sys.argv[1]) is not None
except ModuleNotFoundError:
    found = False
sys.exit(0 if found else 1)
PY
    then
        return 0
    fi
    mohh_die "python module '$module_name' is not available${hint:+ ($hint)}"
}

# --- Resource sizing -------------------------------------------------------

# Usable workers: explicit request wins, then MOHH_WORKERS, then the SLURM
# allocation, then CPU affinity. Mirrors mohh.core.parallel.available_workers.
mohh_available_workers() {
    local requested="${1:-0}"
    local variable digits
    if [ "$requested" -ge 1 ] 2>/dev/null; then
        echo "$requested"
        return
    fi
    if [ -n "${MOHH_WORKERS:-}" ] && [ "$MOHH_WORKERS" -ge 1 ] 2>/dev/null; then
        echo "$MOHH_WORKERS"
        return
    fi
    for variable in SLURM_CPUS_PER_TASK SLURM_CPUS_ON_NODE; do
        digits=""
        local raw="${!variable:-}"
        local character
        for ((i = 0; i < ${#raw}; i++)); do
            character="${raw:i:1}"
            if [[ "$character" =~ [0-9] ]]; then
                digits+="$character"
            elif [ -n "$digits" ]; then
                break
            fi
        done
        if [ -n "$digits" ] && [ "$digits" -ge 1 ]; then
            echo "$digits"
            return
        fi
    done
    nproc 2>/dev/null || echo 1
}

# Workers for the search on this node: every assigned core, minus a small
# reserve for the parent process, the OS and (on a GPU node) vLLM's
# tokenizer threads. The reserve is a share of the cores, not a fixed number.
mohh_search_workers() {
    local total reserve
    total="$(mohh_available_workers 0)"
    reserve="${MOHH_RESERVE:-0}"
    if [ "$reserve" -le 0 ] 2>/dev/null; then
        # ~5% reserve, at least one core when many cores are assigned.
        reserve=$(( total > 20 ? (total + 19) / 20 : 0 ))
    fi
    local workers=$(( total - reserve ))
    [ "$workers" -ge 1 ] || workers=1
    echo "$workers"
}

# --- Reproducible run records ---------------------------------------------

# Write the environment, code and job identity next to the results so a run
# can be explained later without re-executing it.
mohh_write_provenance() {
    local target="$1"
    mkdir -p "$target"
    {
        echo "date        : $(date -Is)"
        echo "host        : $(hostname)"
        echo "job         : ${SLURM_JOB_ID:-local}"
        echo "nodes       : ${SLURM_JOB_NODELIST:-none}"
        echo "partition   : ${SLURM_JOB_PARTITION:-none}"
        echo "cpus        : ${SLURM_CPUS_PER_TASK:-unset}"
        echo "code_sha    : $(cd "${SLURM_SUBMIT_DIR:-$PWD}" && git rev-parse HEAD 2>/dev/null || echo unknown)"
        echo "branch      : $(cd "${SLURM_SUBMIT_DIR:-$PWD}" && git rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
        echo "lock_sha    : $(sha256sum "${SLURM_SUBMIT_DIR:-$PWD}/uv.lock" 2>/dev/null | cut -d' ' -f1 || echo unknown)"
        echo "python      : $(python --version 2>&1)"
        echo "pymoo       : $(python -c 'import pymoo; print(pymoo.__version__)' 2>/dev/null || echo unknown)"
        echo "numpy       : $(python -c 'import numpy; print(numpy.__version__)' 2>/dev/null || echo unknown)"
        echo "dirty       : $(cd "${SLURM_SUBMIT_DIR:-$PWD}" && git status --porcelain 2>/dev/null | wc -l) changed files"
    } > "$target/provenance.txt"
    mohh_log "provenance  : $target/provenance.txt"
}
