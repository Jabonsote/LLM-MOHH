#!/usr/bin/env python3
"""Build a final-evaluation config bound to a finished GE run.

Reads the GE ``run.json`` of a completed search, takes the real
``operator_artifact_id`` of a representative (``Best`` by default) and writes
a final-evaluation config that the strict parser accepts. Use it right after
the GE search in the same job, so the final evaluation consumes the operator
that GE actually produced.

Usage:
    uv run python scripts/analysis/final_ge_config.py <ge_run_dir> \
        --output final.json [--instances N] [--repetitions 3] [--workers 0]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _best_operator(run_dir: Path, representative: str) -> str:
    results = sorted(run_dir.rglob("run.json"))
    if not results:
        raise SystemExit(f"no run.json under {run_dir}")
    payload = json.loads(results[-1].read_text(encoding="utf-8"))
    result = payload.get("result") or {}
    record = (result.get("operator_artifacts") or {}).get(representative) or {}
    artifact = record.get("operator_artifact_id")
    if not artifact:
        raise SystemExit(
            f"run.json has no {representative} operator artifact; "
            f"available: {sorted(result.get('operator_artifacts') or {})}"
        )
    return str(artifact)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ge_run_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--instances", type=int, default=5)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--first-seed", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--representative", default="Best")
    parser.add_argument("--dataset-root", default=".")
    parser.add_argument(
        "--manifest",
        default="data/mqap/test-manifest.json",
    )
    args = parser.parse_args()

    artifact = _best_operator(args.ge_run_dir, args.representative)
    config = {
        "dataset_root": args.dataset_root,
        "manifest_path": args.manifest,
        "dataset_split": "test",
        "instance_ids": [f"instance-{index}" for index in range(args.instances)],
        "candidates": [
            {
                "candidate_id": "ge",
                "method": "ge",
                "operator_id": "ge",
                "operator_artifact_id": artifact,
                "generator_moea_id": "moead",
                "representative": args.representative,
            },
            {
                "candidate_id": "cx",
                "method": "cx",
                "operator_id": "cx",
                "operator_artifact_id": "trusted-classical-cx-v1",
            },
            {
                "candidate_id": "pmx",
                "method": "pmx",
                "operator_id": "pmx",
                "operator_artifact_id": "trusted-classical-pmx-v1",
            },
            {
                "candidate_id": "ox",
                "method": "ox",
                "operator_id": "ox",
                "operator_artifact_id": "trusted-classical-ox-v1",
            },
        ],
        "evaluators": [
            {
                "evaluator_moea_id": "moead",
                "parameters": {"neighbors": 10, "generations": 500},
                "mutation_id": "none",
                "mutation_probability": 0,
                "crossover_probability": 1.0,
            }
        ],
        "repetitions": [
            {"repetition": index, "seed": args.first_seed + index}
            for index in range(args.repetitions)
        ],
        "budgets": [
            {"budget_id": "nominal-evaluations-10k", "evaluations": 10_500},
            {"budget_id": "nominal-evaluations-30k", "evaluations": 31_500},
            {"budget_id": "nominal-evaluations-50k", "evaluations": 52_500},
        ],
        "sampling_configuration_id": "morales-random-keys-seeded-v1",
        "paired_initial_population": True,
        "workers": args.workers,
        "provenance": {
            "campaign": "ge-then-final-single-job",
            "ge_run_dir": str(args.ge_run_dir.resolve()),
            "ge_representative": args.representative,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
