#!/usr/bin/env bash
# Shared helpers for the end-to-end campaign scripts.

campaign_root() {
  ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
  cd "$ROOT"
  OUT="${OUT:-fast/campaigns}"
  mkdir -p "$OUT"
}

run_ge() {
  local config="${1:-configs/real-ge-medium.json}"
  local run="$OUT/ge"
  rm -rf "$run"
  uv run mohh search ge validate "$config"
  uv run mohh search ge run "$config" --output-dir "$run"
  echo "GE operators: $run/operators"
}

run_llm() {
  local config="${1:-configs/real-llamea.json}"
  local run="$OUT/llm"
  rm -rf "$run"
  uv run mohh search llamea validate "$config"
  MOHH_SANDBOX_BACKEND="${MOHH_SANDBOX_BACKEND:-docker}" \
    uv run mohh search llamea run "$config" --output-dir "$run"
  local operators
  operators="$(find "$run" -path '*/operators' -type d -print -quit)"
  echo "LLM operators: ${operators:-none}"
}

run_final() {
  local config="$1"
  shift
  uv run mohh evaluate final validate "$config"
  MOHH_SANDBOX_BACKEND="${MOHH_SANDBOX_BACKEND:-docker}" \
    uv run mohh evaluate final run "$config" --output-dir "$OUT/final" "$@"
  uv run python scripts/analysis/analyze_pofs.py "$OUT/final" --out "$OUT/final/analysis"
}
