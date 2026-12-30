#!/usr/bin/env python3
"""Build a final-evaluation config bound to a finished GE run.

Reads the GE ``run.json`` of a completed search, takes the real
``operator_artifact_id`` of a representative (``Best`` by default) and writes
a final-evaluation config that the strict parser accepts. Use it right after
the GE search in the same job, so the final evaluation consumes the operator
that GE actually produced.

Evaluators, repetitions and budgets come from the canonical immutable
final-evaluation profile (``mohh.moea.profile``): the five solvers
MOEA/D, NSGA-II, SMS-EMOA, RVEA and NSGA-III at population 105 with 500
generations, mutation off and crossover probability 1.0; 31 repetitions
with seeds 0..30; budgets 10500/31500/52500 (checkpoint generations
100/300/500 at population 105). SMS-EMOA is excluded only from the four
scaled n=100 hard instances (K=4,5,8,10); it remains enabled for all other
test instances. ``--repetitions``/``--first-seed`` override
the canonical repetition count/start but default to the canonical values.

Usage:
    uv run python scripts/analysis/final_ge_config.py <ge_run_dir> \
        --output final.json [--instances N] [--workers 0]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mohh.moea.profile import (
    FINAL_N_EXPERIMENTS,
    FINAL_PROFILE_ID,
    FINAL_SEEDS,
    canonical_final_budgets_payload,
    canonical_final_evaluators,
    canonical_final_repetitions,
)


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


def _manifest_instance_ids(manifest: Path, count: int | None) -> list[str]:
    """Return all manifest ids, or the first ``count`` ids for a smoke run."""
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    ids = [str(record["id"]) for record in payload["instances"]]
    if count is None:
        return ids
    if count < 1 or count > len(ids):
        raise SystemExit(f"instances must be between 1 and {len(ids)}")
    return ids[:count]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ge_run_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--instances",
        type=int,
        default=None,
        help="number of manifest instances; default: all instances",
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=FINAL_N_EXPERIMENTS,
        help=f"repetitions per cell (canonical default: {FINAL_N_EXPERIMENTS})",
    )
    parser.add_argument(
        "--first-seed",
        type=int,
        default=FINAL_SEEDS[0],
        help=f"seed of repetition 0 (canonical default: {FINAL_SEEDS[0]})",
    )
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--representative", default="Best")
    parser.add_argument(
        "--dataset-root",
        default=str(Path.cwd().resolve()),
        help="dataset root (default: current repository directory)",
    )
    parser.add_argument(
        "--manifest",
        default="data/mqap/test-manifest.json",
    )
    args = parser.parse_args()

    artifact = _best_operator(args.ge_run_dir, args.representative)
    instance_ids = _manifest_instance_ids(
        Path(args.dataset_root) / args.manifest, args.instances
    )
    config = {
        "dataset_root": args.dataset_root,
        "manifest_path": args.manifest,
        "dataset_split": "test",
        "instance_ids": instance_ids,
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
        "evaluators": canonical_final_evaluators(instance_ids),
        "repetitions": canonical_final_repetitions(
            first_seed=args.first_seed, repetitions=args.repetitions
        ),
        "budgets": canonical_final_budgets_payload(),
        "sampling_configuration_id": "morales-random-keys-seeded-v1",
        "paired_initial_population": True,
        "workers": args.workers,
        "provenance": {
            "campaign": "ge-then-final-single-job",
            "final_profile": FINAL_PROFILE_ID,
            "ge_run_dir": str(args.ge_run_dir.resolve()),
            "ge_representative": args.representative,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
