#!/usr/bin/env python3
"""Final evaluation of the LLaMEA incumbent against the classics.

Builds a final-evaluation config from a completed LLaMEA run directory
plus the classic CX/PMX/OX candidates, under the canonical immutable
final profile (5 solvers, population 105, 500 generations, budgets
10500/31500/52500, 31 repetitions seeds 0..30, mutation off, crossover
probability 1.0) -- the same profile the GE generator uses, so both
searches are measured by exactly the same evaluation. SMS-EMOA is excluded
only from the four scaled n=100 hard instances (K=4,5,8,10). Writes the
config next to the run so the evaluation can be reproduced with:

    mohh evaluate final run <output_dir>/final-eval.json \
        --output-dir <output_dir>/final-run \
        --operator-artifact-dir <llm_run_dir>

Usage:
    python scripts/analysis/final_llm_vs_classics.py <llm_run_dir> \
        [--instances N] [--repetitions 31] [--workers 0]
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


def _incumbent(run_dir: Path) -> tuple[str, str]:
    results = sorted(run_dir.rglob("llamea-result.json"))
    if not results:
        raise SystemExit(f"no llamea-result.json under {run_dir}")
    payload = json.loads(results[-1].read_text(encoding="utf-8"))
    model = str(
        payload.get("model")
        or payload.get("generator_model_id")
        or "openai/gpt-oss-20b"
    )
    selection = payload.get("historical_selection") or {}
    artifact = selection.get("best_artifact_sha256") or payload.get("incumbent_sha256")
    if not artifact:
        raise SystemExit("LLaMEA result has no final operator artifact")
    return str(artifact), model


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
    parser.add_argument("run_dir", type=Path)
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
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--dataset-root",
        default=str(Path.cwd().resolve()),
        help="dataset root (default: current repository directory)",
    )
    parser.add_argument("--manifest", default="data/mqap/test-manifest.json")
    args = parser.parse_args()

    incumbent, generator_model = _incumbent(args.run_dir)
    manifest_path = Path(args.dataset_root) / args.manifest
    instance_ids = _manifest_instance_ids(manifest_path, args.instances)
    config = {
        "dataset_root": args.dataset_root,
        "manifest_path": args.manifest,
        "dataset_split": "test",
        "instance_ids": instance_ids,
        "candidates": [
            {
                "candidate_id": "llamea",
                "method": "llamea",
                "operator_id": "llamea",
                "operator_artifact_id": incumbent,
                "generator_model_id": generator_model,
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
            "campaign": "llamea-then-final",
            "final_profile": FINAL_PROFILE_ID,
            "llm_run_dir": str(args.run_dir.resolve()),
        },
    }
    output = args.output or (args.run_dir / "final-eval.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
