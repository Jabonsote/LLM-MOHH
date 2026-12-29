#!/usr/bin/env bash
# Watch one LLaMEA output and resume it only after both Slurm jobs disappear.
set -euo pipefail

REMOTE_USER="${REMOTE_USER:-javier.ramirez}"
REMOTE_HOST="${REMOTE_HOST:-158.97.9.144}"
REMOTE_ROOT="${REMOTE_ROOT:-/LUSTRE/javier.ramirez/LLM-MOHH}"
OUTPUT_ROOT="${1:?usage: $0 results/llamea3-resume-YYYYMMDD-HHMMSS [interval-seconds]}"
INTERVAL="${2:-240}"
LOG_FILE="${MOHH_WATCH_LOG:-$HOME/.cache/mohh-llamea-watch.log}"
mkdir -p "$(dirname "$LOG_FILE")"

remote() {
    local password
    password="$(secret-tool lookup service mohh account "$REMOTE_USER" host "$REMOTE_HOST")"
    SSHPASS="$password" sshpass -e ssh \
        -o PubkeyAuthentication=no -o PreferredAuthentications=password \
        -o ConnectTimeout=20 "$REMOTE_USER@$REMOTE_HOST" "$1"
}

while :; do
    snapshot="$(remote "
        set -e
        cd '$REMOTE_ROOT'
        jobs=\$(squeue -h -u \"\$USER\" -o '%j' | awk '\$1 ~ /^mohh-(llm|lla)/ {n++} END {print n+0}')
        progress='$OUTPUT_ROOT/seed-42/progress.txt'
        phase=missing
        generation=unknown
        if [ -f \"\$progress\" ]; then
            phase=\$(awk -F: '/^phase/{gsub(/^ +| +$/,\"\",\$2); print \$2}' \"\$progress\" | tail -1)
            generation=\$(awk -F: '/^generation/{gsub(/^ +| +$/,\"\",\$2); print \$2}' \"\$progress\" | tail -1)
        fi
        checkpoint=\$(find '$OUTPUT_ROOT/seed-42' -type f -path '*/runs/seed-42*/progress.txt' -printf '%T@ %h\\n' 2>/dev/null | sort -nr | head -1 | cut -d' ' -f2- || true)
        printf '%s\\t%s\\t%s\\t%s\\n' \"\$jobs\" \"\$phase\" \"\$generation\" \"\$checkpoint\"
    ")"
    IFS=$'\t' read -r jobs phase generation checkpoint <<< "$snapshot"
    printf '%s jobs=%s phase=%s generation=%s checkpoint=%s\n' \
        "$(date -Is)" "$jobs" "$phase" "$generation" "${checkpoint:-none}" >> "$LOG_FILE"

    if [ "$jobs" -gt 0 ]; then
        sleep "$INTERVAL"
        continue
    fi
    if [ "$phase" = "COMPLETE" ]; then
        exit 0
    fi

    remote "
        set -e
        cd '$REMOTE_ROOT'
        git pull --ff-only origin main
        if [ -n '$checkpoint' ] && [ -f '$checkpoint/run.json' ]; then
            # Resume with the persisted configuration identity; a checkpoint
            # must not be rejected just because the repository config evolved.
            RESUME_CONFIG=\$(cd \"$checkpoint/../..\" && pwd)/configuration.json
            RESUME_FROM='$checkpoint' CONFIG=\"\$RESUME_CONFIG\" RESUME_IN_PLACE=1 OUTPUT='$OUTPUT_ROOT' \
            GPU_NODE=graphos3 MAX_MODEL_LEN=16384 GPU_MEM_UTIL=0.85 TIME=3-00:00:00 \
            bash deploy/slurm/llama-all.sh
        else
            OUTPUT='$OUTPUT_ROOT' GPU_NODE=graphos3 MAX_MODEL_LEN=16384 \
            GPU_MEM_UTIL=0.85 TIME=3-00:00:00 bash deploy/slurm/llama-all.sh
        fi
    " >> "$LOG_FILE" 2>&1
    sleep "$INTERVAL"
done
