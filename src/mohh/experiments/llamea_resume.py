"""Validation and lineage for restarting an interrupted LLaMEA prior screen."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

from mohh.core.identity import config_id
from mohh.core.storage import json_bytes
from mohh.evaluation import EvaluationContext
from mohh.experiments.store import ExperimentRun
from mohh.infrastructure.checkpoints.llamea import load_llamea_checkpoint
from mohh.infrastructure.checkpoints.models import CheckpointIdentity
from mohh.infrastructure.permutation_source_artifact import PermutationSourceArtifact
from mohh.search.llamea.state import LLaMEASearchState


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
    _reindex_ledger(run, directory)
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
                "resume_kind": "search"
                if _has_search_checkpoint(source)
                else "strong-prior-screening",
                "source_experiment_id": source.experiment_id,
                "source_run_id": source.run_id,
                "destination_experiment_id": run.experiment_id,
                "prompt_revision": "strategy-memory-v2",
                "policy": (
                    "restore-last-complete-checkpoint"
                    if _has_search_checkpoint(source)
                    else "restart-full-cohort"
                ),
            }
        ),
    )


def load_interrupted_llamea_run(
    source: Path,
    configuration: dict[str, Any],
    provenance: dict[str, Any],
) -> tuple[ExperimentRun, LLaMEASearchState[PermutationSourceArtifact] | None]:
    """Load the latest complete search checkpoint or restart prior screening."""
    if source.is_symlink() or not source.is_dir():
        raise ValueError("LLaMEA resume source must be a run directory")
    directory = source.resolve()
    if directory.parent.name != "runs":
        raise ValueError("LLaMEA resume source must be inside an experiment run store")
    run = ExperimentRun(directory.parent.parent.name, directory.name, directory)
    if run.experiment_id != _experiment_id(configuration, provenance):
        raise ValueError("LLaMEA resume configuration does not match the source run")
    _reindex_ledger(run, directory)
    records = run.verify()
    if _read_json(directory.parent.parent / "configuration.json") != configuration:
        raise ValueError("LLaMEA resume configuration does not match the source run")
    if _read_json(directory.parent.parent / "provenance.json") != provenance:
        raise ValueError("LLaMEA resume provenance does not match the source run")
    latest = _resume_status(run)
    stale_search = (
        os.environ.get("MOHH_ALLOW_STALE_RESUME") == "1"
        and latest["status"] == "running"
        and _has_search_checkpoint(run)
    )
    if latest["status"] not in {"failed", "interrupted"} and not stale_search:
        if (run.directory / "events" / "strong-prior-screening.json").is_file():
            raise ValueError("completed LLaMEA prior screenings cannot be resumed")
        raise ValueError("only interrupted LLaMEA runs can be resumed")
    stage = "search" if stale_search else latest["details"].get("experiment_stage")
    if stage == "prior-screening":
        return load_interrupted_prior_screening(source, configuration, provenance), None
    if stage != "search":
        raise ValueError("LLaMEA run did not stop during screening or search")
    return run, _load_search_checkpoint(run, records)


def _resume_status(run: ExperimentRun) -> dict[str, Any]:
    latest = _latest_status(run)
    if (
        latest["status"] != "running"
        or os.environ.get("MOHH_ALLOW_STALE_RESUME") != "1"
    ):
        return latest
    return {
        **latest,
        "status": "interrupted",
        "details": {**latest["details"], "experiment_stage": "search"},
    }


def load_cluster_continuation(
    source: Path, configuration: dict[str, Any], provenance: dict[str, Any]
):
    """Allow only the documented two-process to vectorized cluster transition."""
    from copy import deepcopy

    previous = deepcopy(configuration)
    if (
        previous["moea"]["name"] != "parallel_moead"
        or previous["moea"]["parameters"].get("parallel_processes") != 1
        or previous["generation"]["provider"] != "vllm"
        or previous["generation"]["max_requests"] is not None
        or previous["search"]["generation_retries"] is not None
    ):
        raise ValueError("LLaMEA resume configuration does not match the source run")
    previous["moea"]["parameters"]["parallel_processes"] = 2
    previous["generation"]["max_requests"] = 4650
    previous["search"]["generation_retries"] = 2
    run, state = load_interrupted_llamea_run(source, previous, provenance)
    if state is None or state.generation_state is None or state.evaluator_state is None:
        raise ValueError("cluster continuation requires a search checkpoint")
    generator = dict(state.generation_state)
    evaluator = dict(state.evaluator_state)
    context = EvaluationContext(**evaluator["context"])
    if (
        generator["configuration_id"] != config_id(previous["generation"])
        or generator["max_requests"] != 4650
        or state.generation_retries != 2
        or context.budget_id != "moea-config:" + config_id(previous["moea"])
    ):
        raise ValueError("cluster checkpoint identity mismatch")
    updated = replace(
        context, budget_id="moea-config:" + config_id(configuration["moea"])
    )
    archives = {}
    for key, archive in evaluator["archives"].items():
        if archive["context_id"] != context.archive_id(key):
            raise ValueError("cluster archive identity mismatch")
        archives[key] = {**archive, "context_id": updated.archive_id(key)}
    evaluator["archives"] = archives
    evaluator["context"] = {**evaluator["context"], "budget_id": updated.budget_id}
    generator.update(
        configuration_id=config_id(configuration["generation"]), max_requests=None
    )
    return run, replace(
        state,
        generation_retries=None,
        generation_state=generator,
        evaluator_state=evaluator,
    )


def _load_search_checkpoint(
    run: ExperimentRun, records: tuple[dict[str, Any], ...]
) -> LLaMEASearchState[PermutationSourceArtifact]:
    def sequence(path: Path) -> int | None:
        name = path.name
        prefix = "checkpoint-"
        suffix = ".json"
        if not name.startswith(prefix) or not name.endswith(suffix):
            return None
        value = name[len(prefix) : -len(suffix)]
        return int(value) if value.isdecimal() else None

    candidates = []
    for record in records:
        path = run.directory / record["path"]
        checkpoint_sequence = sequence(path)
        if checkpoint_sequence is not None:
            candidates.append((checkpoint_sequence, path))
    checkpoints = sorted(
        candidates,
        key=lambda item: item[0],
    )
    if not checkpoints:
        raise ValueError("LLaMEA search run has no complete checkpoint")
    _, state = load_llamea_checkpoint(
        checkpoints[-1][1],
        expected_identity=CheckpointIdentity(run.experiment_id, "llamea-source-1"),
        decode_candidate=_decode_source,
    )
    return state


def _decode_source(payload: object) -> PermutationSourceArtifact:
    if not isinstance(payload, dict):
        raise ValueError("LLaMEA checkpoint operator payload is invalid")
    return PermutationSourceArtifact.from_payload(payload)


def _has_search_checkpoint(run: ExperimentRun) -> bool:
    return any(
        path.name.removeprefix("checkpoint-").removesuffix(".json").isdecimal()
        for path in run.directory.glob("checkpoints/checkpoint-*.json")
    )


def _latest_status(run: ExperimentRun) -> dict[str, Any]:
    _validate_status_history(run)
    return _read_json(sorted(run.directory.glob("status-*.json"))[-1])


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
    valid_history = (
        statuses[0]["status"] == "created"
        and bool(statuses[1:-1])
        and all(item["status"] == "running" for item in statuses[1:-1])
    )
    stale_retry_history = (
        os.environ.get("MOHH_ALLOW_STALE_RESUME") == "1"
        and latest["status"] in {"running", "failed", "interrupted"}
        and statuses[0]["status"] == "created"
        and all(
            item["status"] in {"running", "failed", "interrupted"}
            for item in statuses[1:]
        )
    )
    if not valid_history and not stale_retry_history:
        raise ValueError("only failed LLaMEA screening or search runs can be resumed")
    if (
        latest["status"] == "completed"
        and (run.directory / "events" / "strong-prior-screening.json").is_file()
    ):
        raise ValueError("completed LLaMEA prior screenings cannot be resumed")
    if (
        latest["status"] == "running"
        and os.environ.get("MOHH_ALLOW_STALE_RESUME") == "1"
    ):
        return
    if latest["status"] not in {"failed", "interrupted"}:
        raise ValueError("only failed LLaMEA screening or search runs can be resumed")
    if latest["details"].get("experiment_stage") not in {"prior-screening", "search"}:
        raise ValueError("LLaMEA run did not stop during screening or search")


def _experiment_id(configuration: dict[str, Any], provenance: dict[str, Any]) -> str:
    return config_id({"configuration": configuration, "provenance": provenance})


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read LLaMEA resume artifact: {path.name}") from error
    if not isinstance(value, dict):
        raise ValueError(f"LLaMEA resume artifact must be an object: {path.name}")
    return value


def _reindex_ledger(run: ExperimentRun, directory: Path) -> None:
    ledger = directory / "llm" / "events.jsonl"
    if ledger.is_file():
        run.artifacts.replace("llm", ledger.name, ledger.read_bytes())
