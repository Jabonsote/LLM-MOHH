#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

if [[ -f .venv/bin/activate ]]; then
  # Keep config generation and final evaluation in the repository environment.
  # uv still verifies the lockfile, but every command uses this activated env.
  source .venv/bin/activate
else
  printf 'error: local environment not found: %s/.venv\n' "$ROOT_DIR" >&2
  exit 1
fi

OUTPUT_DIR="${OUTPUT_DIR:-results/final-llm-local/$(date '+%Y%m%d-%H%M%S')}"
mkdir -p "$OUTPUT_DIR"

RUN_DIR="$(find results/llm-local \
  -path '*/runs/seed-*' \
  -type d \
  -printf '%T@ %p\n' 2>/dev/null \
  | sort -nr \
  | head -1 \
  | cut -d' ' -f2-)"

[[ -n "$RUN_DIR" ]] || {
  printf 'error: no LLaMEA run found under results/llm-local\n' >&2
  exit 1
}

if [[ -n "${CONFIG_FINAL:-}" ]]; then
  [[ -f "$CONFIG_FINAL" ]] || {
    printf 'error: final configuration not found: %s\n' "$CONFIG_FINAL" >&2
    exit 1
  }
else
  CONFIG_FINAL="$RUN_DIR/final-eval.json"
  uv run --no-sync python scripts/analysis/final_llm_vs_classics.py \
    "$RUN_DIR" \
    --output "$CONFIG_FINAL"
fi

if [[ "${CONFIG_FINAL}" == *final-full-smoke.json ]]; then
  printf 'error: final-full-smoke.json is a smoke configuration; omit CONFIG_FINAL for the scientific final evaluation\n' >&2
  exit 1
fi

if ! find "$RUN_DIR" -name llamea-result.json -type f -print -quit | grep -q .; then
  printf 'error: the selected LLaMEA run has no llamea-result.json; search must finish before scientific final evaluation\n' >&2
  printf 'run selected: %s\n' "$RUN_DIR" >&2
  exit 1
fi

uv run --no-sync mohh evaluate final validate "$CONFIG_FINAL"

printf 'final configuration: %s\n' "$CONFIG_FINAL"
printf 'operator artifacts: %s\n' "$RUN_DIR"
printf 'output: %s\n' "$OUTPUT_DIR"

MOHH_SANDBOX_BACKEND="${MOHH_SANDBOX_BACKEND:-docker}" \
uv run --no-sync mohh evaluate final run "$CONFIG_FINAL" \
  --output-dir "$OUTPUT_DIR" \
  --operator-artifact-dir "$RUN_DIR" \
  2>&1 | tee "$OUTPUT_DIR.log"
