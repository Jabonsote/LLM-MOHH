#!/usr/bin/env bash
# Complete LLM campaign: validate, run the LLaMEA search and keep every operator.
#
# Usage: scripts/campaigns/run_llm_campaign.sh [config] [-- final-eval-config]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_campaign.sh"
campaign_root

run_llm "${1:-configs/real-llamea.json}"

if [[ "${2:-}" == "--" && -n "${3:-}" ]]; then
  run_final "$3" --operator-artifact-dir "$OUT/llm"
fi
