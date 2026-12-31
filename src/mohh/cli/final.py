"""CLI commands for configured final evaluations."""

from __future__ import annotations

import argparse
import json
import os
import signal
from pathlib import Path
from typing import Any

from mohh.cli.io import load_json
from mohh.experiments.configured_final_evaluation import (
    run_configured_final_evaluation,
)
from mohh.experiments.final_operator_resolver import build_final_operator_resolver
from mohh.experiments.final_run_config import FinalRunConfig, parse_final_run_config
from mohh.experiments.final_run_resume import load_partial_final_run
from mohh.experiments.final_run_setup import resolve_final_design
from mohh.experiments.labels import catalog as catalog_map
from mohh.infrastructure.sandbox import (
    SandboxPolicy,
    SandboxUnavailable,
)
from mohh.infrastructure.sandbox_backends import sandbox_from_environment
from mohh.infrastructure.sandbox_preflight import probe_sandbox
from mohh.operators.registry import available_operators, permutation_pair


def run_final_command(args: argparse.Namespace) -> None:
    """Validate or execute the final-evaluation design from a JSON file."""
    signal.signal(signal.SIGTERM, _interrupt_on_sigterm)
    resume_state = (
        load_partial_final_run(args.run_dir) if args.final_action == "resume" else None
    )
    config = (
        resume_state.config
        if resume_state is not None
        else _load_config(args.configuration)
    )
    _validate_trusted_operators(config)
    if args.final_action == "validate":
        if resume_state is None:
            resolve_final_design(config)
        print(json.dumps(_validation_summary(config), sort_keys=True))
        return

    artifact_roots = _artifact_roots(getattr(args, "operator_artifact_dir", []))
    has_llamea = any(item.method == "llamea" for item in config.candidates)
    sandbox = sandbox_from_environment() if has_llamea else None
    policy = SandboxPolicy() if has_llamea else None
    operator_resolver = build_final_operator_resolver(
        config.candidates,
        artifact_roots=artifact_roots,
        sandbox=sandbox,
        sandbox_policy=policy,
    )
    if sandbox is not None and policy is not None:
        capability = probe_sandbox(sandbox, policy)
        if not capability.available:
            diagnostic = capability.diagnostic or "sandbox probe failed"
            raise SandboxUnavailable(f"configured sandbox is unavailable: {diagnostic}")
    if resume_state is None:
        result = run_configured_final_evaluation(
            config,
            args.output_dir,
            operator_resolver=operator_resolver,
        )
    else:
        result = run_configured_final_evaluation(
            config,
            args.output_dir,
            operator_resolver=operator_resolver,
            resume_state=resume_state,
        )
    print(result.run.directory)


def _interrupt_on_sigterm(_signum: int, _frame: object) -> None:
    raise KeyboardInterrupt("final evaluation received SIGTERM")


def _artifact_roots(values: list[Path]) -> list[Path]:
    """Expand catalog labels (GE1, LLM2, custom names) or literal directories."""
    catalog = Path(os.environ.get("MOHH_RUN_CATALOG", "runs"))
    known = catalog_map(catalog) if catalog.is_dir() else {}
    roots: list[Path] = []
    for value in values:
        text = str(value).strip().upper()
        if text in known:
            entry = known[text]
            print(f"{entry.label}: {entry.run_dir}")
            roots.append(Path(entry.run_dir))
        else:
            roots.append(value)
    return roots


def _load_config(path: Path) -> FinalRunConfig:
    document = load_json(path)
    if not isinstance(document, dict):
        raise ValueError("final evaluation configuration must be a JSON object")
    document = dict(document)
    dataset_root = document.get("dataset_root")
    if isinstance(dataset_root, str) and not Path(dataset_root).is_absolute():
        document["dataset_root"] = str((path.resolve().parent / dataset_root).resolve())
    return parse_final_run_config(document)


def _validate_trusted_operators(config: FinalRunConfig) -> None:
    for candidate in config.candidates:
        if candidate.method in {"ge", "llamea"}:
            continue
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
