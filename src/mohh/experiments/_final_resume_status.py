"""Readers for partial final-run status history and artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mohh.experiments.store import ExperimentRun


def load_experiment_run(directory: Path) -> ExperimentRun:
    """Build an experiment run from a validated on-disk directory."""
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("resume source must be a partial final-evaluation run")
    resolved = directory.resolve()
    if resolved.parent.name != "runs" or not resolved.parent.parent.name:
        raise ValueError("resume source is not inside an experiment run store")
    return ExperimentRun(resolved.parent.parent.name, resolved.name, resolved)


def read_partial_status(run: ExperimentRun) -> dict[str, Any]:
    """Require the exact created/running/partial status sequence."""
    paths = sorted(run.directory.glob("status-*.json"))
    if len(paths) != 3:
        raise ValueError("resume source is missing its partial status history")
    statuses = []
    for sequence, path in enumerate(paths):
        if path.is_symlink() or path.name != f"status-{sequence:04}.json":
            raise ValueError("partial run status history is invalid")
        payload = read_json_object(path)
        if (
            payload.get("schema") != "experiment-status-1"
            or payload.get("experiment_id") != run.experiment_id
            or payload.get("run_id") != run.run_id
            or type(payload.get("sequence")) is not int
            or payload.get("sequence") != sequence
            or not isinstance(payload.get("status"), str)
            or not isinstance(payload.get("details"), dict)
        ):
            raise ValueError("partial run status record is invalid")
        statuses.append(payload)
    if [item["status"] for item in statuses] not in (
        ["created", "running", "partial"],
        ["created", "running", "failed"],
        ["created", "running", "interrupted"],
    ):
        raise ValueError("only a partial final-evaluation run can be resumed")
    return statuses[-1]


def read_json_object(path: Path) -> dict[str, Any]:
    """Read a JSON object artifact with a descriptive error on failure."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read partial-run artifact {path.name}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"partial-run artifact {path.name} must be a JSON object")
    return payload
