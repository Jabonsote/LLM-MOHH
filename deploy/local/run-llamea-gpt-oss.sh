#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
exec env \
  PROVIDER="${PROVIDER:-openai-compatible}" \
  MODEL="${MODEL:-unsloth/gpt-oss-20b-GGUF:Q4_K_M}" \
  ENDPOINT="${ENDPOINT:-http://127.0.0.1:8080/v1}" \
  SERVER="${SERVER:-llama.cpp}" \
  "$ROOT_DIR/deploy/local/run-llamea.sh" "$@"
