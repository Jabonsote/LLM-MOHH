#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

CONFIG_FINAL="${CONFIG_FINAL:-configs/validation/final-full-smoke.json}"
OUTPUT_DIR="${OUTPUT_DIR:-results/final-llm-local/$(date '+%Y%m%d-%H%M%S')}"

[[ -f "$CONFIG_FINAL" ]] || {
  printf 'error: final configuration not found: %s\n' "$CONFIG_FINAL" >&2
  exit 1
}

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

printf 'final configuration: %s\n' "$CONFIG_FINAL"
printf 'operator artifacts: %s\n' "$RUN_DIR"
printf 'output: %s\n' "$OUTPUT_DIR"

MOHH_SANDBOX_BACKEND="${MOHH_SANDBOX_BACKEND:-docker}" \
uv run --no-sync mohh evaluate final run "$CONFIG_FINAL" \
  --output-dir "$OUTPUT_DIR" \
  --operator-artifact-dir "$RUN_DIR" \
  2>&1 | tee "$OUTPUT_DIR.log"
