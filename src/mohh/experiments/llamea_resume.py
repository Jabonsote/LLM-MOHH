"""Validation and lineage for restarting an interrupted LLaMEA prior screen."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from mohh.experiments.llamea_persistence import json_bytes
from mohh.experiments.store import ExperimentRun


def load_interrupted_prior_screening(
    source: Path,
    configuration: dict[str, Any],
    provenance: dict[str, Any],
) -> ExperimentRun:
    """Verify a failed screening run against the effective current inputs."""
    if source.is_symlink() or not source.is_dir():
        raise ValueError("LLaMEA resume source must be a run directory")
    directory = source.resolve()
    if directory.parent.name != "runs":
        raise ValueError("LLaMEA resume source must be inside an experiment run store")
    run = ExperimentRun(directory.parent.parent.name, directory.name, directory)
    if run.experiment_id != _experiment_id(configuration, provenance):
        raise ValueError("LLaMEA resume configuration does not match the source run")
    records = run.verify()
    if _read_json(directory.parent.parent / "configuration.json") != configuration:
        raise ValueError("LLaMEA resume configuration does not match the source run")
    if _read_json(directory.parent.parent / "provenance.json") != provenance:
        raise ValueError("LLaMEA resume provenance does not match the source run")
    _validate_screening_artifacts(run, records, configuration, provenance)
    _validate_status_history(run)
    return run


def persist_resume_lineage(run: ExperimentRun, source: ExperimentRun) -> None:
    """Record why a new run repeats the complete prior cohort."""
    run.write_artifact(
        "events",
        "resume-lineage.json",
        json_bytes(
            {
                "schema": "llamea-resume-lineage-1",
                "resume_kind": "strong-prior-screening",
                "source_experiment_id": source.experiment_id,
                "source_run_id": source.run_id,
                "policy": "restart-full-cohort",
            }
        ),
    )


def _validate_screening_artifacts(
    run: ExperimentRun,
    records: tuple[dict[str, Any], ...],
    configuration: dict[str, Any],
    provenance: dict[str, Any],
) -> None:
    paths = {record["path"] for record in records}
    if "events/strong-prior-screening.json" in paths:
        raise ValueError("completed LLaMEA prior screenings cannot be resumed")
    prior_hashes = configuration.get("strong_prior_source_sha256")
    initial_hash = configuration.get("initial_source_sha256")
    if (
        not isinstance(initial_hash, str)
        or not isinstance(prior_hashes, list)
        or not prior_hashes
        or not all(isinstance(item, str) for item in prior_hashes)
    ):
        raise ValueError("LLaMEA resume source has no strong-prior screening")
    for source_hash in (initial_hash, *prior_hashes):
        matches = [
            path
            for path in run.directory.joinpath("operators").rglob(f"{source_hash}.py")
            if path.is_file() and not path.is_symlink()
        ]
        if not matches or not any(
            hashlib.sha256(path.read_bytes()).hexdigest() == source_hash
            and path.relative_to(run.directory).as_posix() in paths
            for path in matches
        ):
            raise ValueError("LLaMEA resume source operator integrity check failed")
    resolved = _read_json(run.directory / "raw" / "resolved-run.json")
    expected_context = configuration.get("evaluation", {})
    if (
        resolved.get("schema") != "llamea-run-1"
        or resolved.get("context_id") != expected_context.get("context_id")
        or resolved.get("dataset_split") != expected_context.get("dataset_split")
        or resolved.get("seed") != configuration.get("seed")
        or resolved.get("provenance") != provenance
    ):
        raise ValueError("LLaMEA resume context does not match the source run")


def _validate_status_history(run: ExperimentRun) -> None:
    paths = sorted(run.directory.glob("status-*.json"))
    if not paths:
        raise ValueError("LLaMEA resume source has no status history")
    statuses = []
    for sequence, path in enumerate(paths):
        if path.is_symlink() or not path.is_file():
            raise ValueError("LLaMEA resume status history is invalid")
        status = _read_json(path)
        if (
            set(status)
            != {"schema", "experiment_id", "run_id", "sequence", "status", "details"}
            or status["schema"] != "experiment-status-1"
            or status["experiment_id"] != run.experiment_id
            or status["run_id"] != run.run_id
            or status["sequence"] != sequence
            or path.name != f"status-{sequence:04}.json"
            or not isinstance(status["details"], dict)
        ):
            raise ValueError("LLaMEA resume status history is invalid")
        statuses.append(status)
    latest = statuses[-1]
    if (
        statuses[0]["status"] != "created"
        or not statuses[1:-1]
        or any(item["status"] != "running" for item in statuses[1:-1])
        or latest["status"] not in {"failed", "interrupted"}
    ):
        raise ValueError("only failed LLaMEA prior screenings can be resumed")
    if latest["details"].get("experiment_stage") != "prior-screening":
        raise ValueError("LLaMEA run did not fail during prior screening")


def _experiment_id(configuration: dict[str, Any], provenance: dict[str, Any]) -> str:
    from mohh.core.identity import config_id

    return config_id({"configuration": configuration, "provenance": provenance})


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read LLaMEA resume artifact: {path.name}") from error
    if not isinstance(value, dict):
        raise ValueError(f"LLaMEA resume artifact must be an object: {path.name}")
    return value
