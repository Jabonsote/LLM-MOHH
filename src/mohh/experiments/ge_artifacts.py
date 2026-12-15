"""Versioned publication of GE checkpoints and final results."""

import hashlib
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mohh.configuration.ge import GEExperimentConfig
from mohh.core.provenance import package_provenance
from mohh.core.storage import write_new_bytes, write_new_text
from mohh.evaluation.contracts import EvaluationResult
from mohh.experiments.ge_operator_artifacts import publish_ge_operator_artifacts
from mohh.experiments.ge_verification import artifact_hash
from mohh.infrastructure.checkpoints import (
    CheckpointIdentity,
    checkpoint_state,
    save_checkpoint,
)
from mohh.search.ge.models import GEGenerationSnapshot


def prepare_run(
    output: Path, config: GEExperimentConfig, source: bytes
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Write effective config and provenance before the search starts."""
    grammar_hash = hashlib.sha256(source).hexdigest()
    resolved = config.resolved(grammar_hash)
    (output / "checkpoints").mkdir()
    write_new_bytes(output / "grammar.bnf", source)
    provenance = package_provenance(
        Path(__file__).resolve().parents[1],
        resources={"grammar.bnf": output / "grammar.bnf"},
    )
    experiment_id = config.experiment_id(grammar_hash, provenance)
    write_new_text(
        output / "config.resolved.json", json.dumps(resolved, indent=2) + "\n"
    )
    write_new_text(output / "provenance.json", json.dumps(provenance, indent=2) + "\n")
    return resolved, provenance, experiment_id


def make_candidate_observer(directory: Path) -> Any:
    """Return an observer that persists each evaluated candidate immediately.

    Writes one JSON per candidate under generation-scoped ``candidates/``
    directories (genome, phenotype
    tokens, used codons, fitness after ranking, objective evaluations,
    per-instance front sizes) and appends one cost
    line to the run's cost tracker, so a long GE generation is inspectable
    from the first evaluated individual instead of only at generation end.
    Best-effort: observability never fails the search.
    """
    state: dict[str, Any] = {"evaluated": 0, "evaluations": 0}

    def observe(
        individual: object, result: EvaluationResult, fitness: float | None
    ) -> None:
        try:
            state["evaluated"] += 1
            state["evaluations"] += int(result.evaluations)
            _write_candidate(directory, individual, result, fitness)
            _record_candidate_cost(directory, result, state)
        except Exception:  # noqa: BLE001 - observability must never fail a search
            return

    return observe


def _write_candidate(
    directory: Path,
    individual: object,
    result: EvaluationResult,
    fitness: float | None,
) -> None:
    candidates = directory / "candidates"
    candidates.mkdir(parents=True, exist_ok=True)
    generation = _candidate_generation(result.candidate_id)
    generation_directory = candidates / f"generation-{generation:04d}"
    generation_directory.mkdir(parents=True, exist_ok=True)
    path = generation_directory / f"{result.candidate_id}.json"
    if path.exists():
        return
    fronts = {
        instance: {
            "points": int(front.shape[0]) if hasattr(front, "shape") else len(front),  # type: ignore[union-attr]
            "objectives": int(front.shape[1]) if hasattr(front, "shape") else 0,  # type: ignore[union-attr]
        }
        for instance, front in result.fronts.items()
    }
    mapping = getattr(individual, "mapping", None)
    phenotype = getattr(mapping, "phenotype", None) if mapping is not None else None
    payload = {
        "schema": "ge-candidate-2",
        "candidate_id": result.candidate_id,
        "genome": list(getattr(individual, "genome", ()) or ()),
        "phenotype": list(phenotype) if phenotype is not None else None,
        "used_codons": int(getattr(mapping, "used_codons", 0) or 0)
        if mapping is not None
        else 0,
        "invalid": bool(getattr(mapping, "invalid", False))
        if mapping is not None
        else False,
        "fitness": fitness,
        "evaluations": int(result.evaluations),
        "instances": len(result.fronts),
        "fronts": fronts,
    }
    write_new_text(path, json.dumps(payload, indent=2) + "\n")


def _candidate_generation(candidate_id: str) -> int:
    """Return the generation folder for an immutable GE candidate record."""
    match = re.match(r"^generation:(\d+):", candidate_id)
    return int(match.group(1)) if match else 0


def _record_candidate_cost(
    directory: Path, result: EvaluationResult, state: dict[str, Any]
) -> None:
    from mohh.core.costs import CostTracker

    key = str(directory.resolve())
    tracker = _GE_COSTS.get(key)
    if tracker is None:
        tracker = CostTracker(directory)
        _GE_COSTS[key] = tracker
    tracker.record(
        0,
        objective_evaluations=int(result.evaluations),
        note=(
            f"candidate={result.candidate_id} "
            f"evaluated={state['evaluated']} total_evaluations={state['evaluations']}"
        ),
    )
    tracker.write_summary()


def publish_checkpoint(
    directory: Path, identity: CheckpointIdentity, snapshot: GEGenerationSnapshot
) -> tuple[int, str]:
    path = directory / "checkpoints" / f"generation-{snapshot.generation:04}.json"
    digest = save_checkpoint(path, identity=identity, state=checkpoint_state(snapshot))
    _record_ge_cost(directory, snapshot)
    return snapshot.generation, digest


_GE_COSTS: dict[str, Any] = {}


def _record_ge_cost(directory: Path, snapshot: GEGenerationSnapshot) -> None:
    """Append one cost/progress line per GE generation (best-effort)."""
    try:
        from mohh.core.costs import CostTracker

        key = str(directory.resolve())
        tracker = _GE_COSTS.get(key)
        if tracker is None:
            tracker = CostTracker(directory)
            _GE_COSTS[key] = tracker
        cohort_entries = int(getattr(snapshot, "evaluations", 0) or 0)
        state = getattr(snapshot, "evaluation_state", None)
        evaluations = (
            int(state.get("evaluation_count", 0))
            if isinstance(state, Mapping)
            else cohort_entries
        )
        population = getattr(snapshot, "population", ()) or ()
        best_id = getattr(population[0], "candidate_id", "") if population else ""
        tracker.record(
            int(snapshot.generation),
            objective_evaluations=evaluations,
            note=f"best={best_id} cohort_entries={cohort_entries}",
        )
        tracker.write_summary()
        target = getattr(getattr(snapshot, "search_config", None), "generations", None)
        phase = (
            "completed"
            if target is not None and int(snapshot.generation) >= int(target)
            else "running"
        )
        tracker.write_status(
            int(snapshot.generation),
            target=target,
            phase=phase,
            evaluations=evaluations,
            cohort_entries=cohort_entries,
            population=len(population),
            best=best_id or "-",
        )
        _write_ge_progress_status(directory, snapshot, evaluations)
    except Exception:  # noqa: BLE001 - observability must never fail a search
        return


def _write_ge_progress_status(
    directory: Path, snapshot: GEGenerationSnapshot, evaluations: int
) -> None:
    """Replace the concise GE status record after each generation boundary."""
    population = getattr(snapshot, "population", ()) or ()
    best = population[0] if population else None
    target = getattr(getattr(snapshot, "search_config", None), "generations", "-")
    generation = int(snapshot.generation)
    state = getattr(snapshot, "evaluation_state", None)
    indicator = (
        state.get("ranking_indicator", "-")
        if isinstance(state, Mapping)
        else "-"
    )
    best_id = getattr(best, "candidate_id", "-") if best is not None else "-"
    best_fitness = getattr(best, "fitness", "-") if best is not None else "-"
    genome = getattr(best, "genome", ()) if best is not None else ()
    fields = {
        "phase": "completed" if generation >= int(target) else "running",
        "generation": generation,
        "target": target,
        "population": len(population),
        "best_id": best_id,
        "best_genome": ",".join(str(codon) for codon in genome) or "-",
        "best_rank": 1 if best is not None else "-",
        "best_score": best_fitness,
        "ranking_indicator": indicator,
        "evaluations": evaluations,
        "cohort_entries": getattr(snapshot, "evaluations", 0),
    }
    line = " ".join(f"{key}={_status_value(value)}" for key, value in fields.items())
    path = directory / "progress.status.txt"
    temporary = directory / ".progress.status.txt.tmp"
    temporary.write_text(line + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _status_value(value: object) -> str:
    """Keep the status record parseable as one line."""
    return str(value).replace("\n", "\\n").replace("\r", "\\r").replace(" ", "_")


def publish_run(directory: Path, payload: dict[str, Any]) -> Path:
    result = payload.get("result")
    if not isinstance(result, dict):
        raise ValueError("GE run payload is missing its result")
    publish_ge_operator_artifacts(directory, result)
    document = {**payload, "schema": "ge-run-7"}
    document["content_sha256"] = artifact_hash(document)
    path = directory / "run.json"
    write_new_text(path, json.dumps(document, indent=2, allow_nan=False) + "\n")
    return path


def publish_failure_status(directory: Path, stage: str, error: Exception) -> Path:
    """Record a failed attempt without presenting it as a completed run."""
    status = {
        "schema": "ge-run-status-1",
        "status": "failed",
        "stage": stage,
        "error": {"type": type(error).__name__, "message": str(error)},
        "verifiable": False,
    }
    path = directory / "status.json"
    write_new_text(path, json.dumps(status, indent=2) + "\n")
    return path


def record_failure(directory: Path, stage: str, error: Exception) -> None:
    """Persist failure details while preserving the original execution error."""
    try:
        publish_failure_status(directory, stage, error)
    except OSError as status_error:
        error.add_note(f"Could not persist failure status: {status_error}")
