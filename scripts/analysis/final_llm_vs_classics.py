#!/usr/bin/env python3
"""Final evaluation of the experimental LLM incumbent against the classics.

Builds a final-evaluation config from a completed LLaMEA run directory plus
the classic CX/PMX/OX/PBX/UOBX candidates, with MOEA/D as evaluator and three
repetitions (seeds 1000, 1001, 1002). Writes the config next to the run so the
evaluation can be reproduced with:

    MOHH_SANDBOX_BACKEND=docker uv run mohh evaluate final run \
        <output_dir>/final-eval.json --output-dir <output_dir>/final-run \
        --operator-artifact-dir <llm_run_dir>

Usage:
    uv run python scripts/analysis/final_llm_vs_classics.py <llm_run_dir>
        [--repetitions 3]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _incumbent_sha(run_dir: Path) -> str:
    results = sorted(run_dir.rglob("llamea-result.json"))
    if not results:
        raise SystemExit(f"no llamea-result.json under {run_dir}")
    payload = json.loads(results[-1].read_text(encoding="utf-8"))
    return str(payload["incumbent_sha256"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    root = Path(".").resolve()
    incumbent = _incumbent_sha(args.run_dir)
    config = {
        "schema_version": "final-evaluation-1",
        "dataset_root": str(root / "data/mqap/kc/original"),
        "manifest_path": str(root / "configs/validation/final-full-test-manifest.json"),
        "dataset_split": "test",
        "instance_ids": ["KC10-2fl-3rl.txt", "KC20-2fl-1uni.txt"],
        "candidates": [
            {
                "candidate_id": "llm-best",
                "method": "llamea",
                "operator_artifact_id": incumbent,
            },
            {"candidate_id": "cx", "method": "cx", "parameters": {}},
            {"candidate_id": "pmx", "method": "pmx", "parameters": {}},
            {"candidate_id": "ox", "method": "ox", "parameters": {}},
            {"candidate_id": "pbx", "method": "pbx", "parameters": {}},
            {"candidate_id": "uobx", "method": "uobx", "parameters": {}},
        ],
        "evaluators": [
            {
                "evaluator_id": "moead",
                "name": "moead",
                "parameters": {"neighbors": 10, "generations": 50},
            }
        ],
        "budgets": [
            {"budget_id": "nominal-evaluations-8", "evaluations": 8},
            {"budget_id": "nominal-evaluations-16", "evaluations": 16},
            {"budget_id": "nominal-evaluations-24", "evaluations": 24},
        ],
        "repetitions": [
            {"repetition": index, "seed": 1000 + index}
            for index in range(args.repetitions)
        ],
    }
    output = args.output or (args.run_dir / "final-eval.json")
    output.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
