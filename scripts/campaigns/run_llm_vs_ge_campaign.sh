#!/usr/bin/env bash
# LLM vs GE campaign: both generators, then one shared final evaluation.
#
# Usage: scripts/campaigns/run_llm_vs_ge_campaign.sh \
#          [final-eval-config] [ge-config] [llm-config]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_campaign.sh"
campaign_root

run_ge "${2:-configs/real-ge-medium.json}"
run_llm "${3:-configs/real-llamea.json}"
run_final "${1:-fast/configs/llm-vs-ge-final-eval.json}" \
  --operator-artifact-dir "$OUT/ge" \
  --operator-artifact-dir "$OUT/llm"
