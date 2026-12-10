#!/usr/bin/env bash
# Complete GE campaign: validate, run the GE search and keep every operator.
#
# Usage: scripts/campaigns/run_ge_campaign.sh [config] [-- final-eval-config]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_campaign.sh"
campaign_root

run_ge "${1:-configs/real-ge-medium.json}"

if [[ "${2:-}" == "--" && -n "${3:-}" ]]; then
  run_final "$3" --operator-artifact-dir "$OUT/ge"
fi
