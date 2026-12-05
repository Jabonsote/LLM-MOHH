"""CLI commands for configured final evaluations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from mohh.cli_io import load_json
from mohh.experiments.configured_final_evaluation import (
    run_configured_final_evaluation,
)
from mohh.experiments.final_run_config import FinalRunConfig, parse_final_run_config
from mohh.experiments.final_run_setup import resolve_final_design
from mohh.operators.permutation import available_operators, permutation_pair


def run_final_command(args: argparse.Namespace) -> None:
    """Validate or execute the final-evaluation design from a JSON file."""
    config = _load_config(args.configuration)
    _validate_trusted_operators(
        config, require_generated_resolver=args.final_action == "run"
    )
    resolve_final_design(config)
    if args.final_action == "validate":
        print(json.dumps(_validation_summary(config), sort_keys=True))
        return

    result = run_configured_final_evaluation(
        config,
        args.output_dir,
        operator_resolver=permutation_pair,
    )
    print(result.run.directory)


def _load_config(path: Path) -> FinalRunConfig:
    document = load_json(path)
    if not isinstance(document, dict):
        raise ValueError("final evaluation configuration must be a JSON object")
    document = dict(document)
    dataset_root = document.get("dataset_root")
    if isinstance(dataset_root, str) and not Path(dataset_root).is_absolute():
        document["dataset_root"] = str((path.resolve().parent / dataset_root).resolve())
    return parse_final_run_config(document)


def _validate_trusted_operators(
    config: FinalRunConfig, *, require_generated_resolver: bool
) -> None:
    for candidate in config.candidates:
        if candidate.method in {"ge", "llamea"}:
            if not require_generated_resolver:
                continue
            raise ValueError(
                f"candidate {candidate.candidate_id!r} requires a registered trusted "
                "GE or LLaMEA operator resolver; the CLI will not treat a classical "
                "operator as a generated artifact"
            )
        if candidate.operator_id != candidate.method:
            raise ValueError(
                f"candidate {candidate.candidate_id!r} classical operator ID must "
                f"match its method {candidate.method!r}"
            )
        try:
            permutation_pair(candidate.operator_id)
        except ValueError as error:
            available = ", ".join(sorted(available_operators()))
            raise ValueError(
                f"candidate {candidate.candidate_id!r} references unavailable "
                f"trusted permutation operator {candidate.operator_id!r}; "
                f"available operators: {available}"
            ) from error


def _validation_summary(config: FinalRunConfig) -> dict[str, Any]:
    return {
        "status": "configuration_valid",
        "validation_scope": "schema, dataset, evaluator and declared matrix preflight",
        "dataset_root": config.dataset_root,
        "dataset_split": config.dataset_split,
        "instances": len(config.instance_ids),
        "candidates": len(config.candidates),
        "evaluators": len(config.evaluators),
        "repetitions": len(config.repetitions),
        "budgets": [item.budget_id for item in config.budgets],
    }
