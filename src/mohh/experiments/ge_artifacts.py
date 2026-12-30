"""Versioned publication of GE checkpoints and final results."""

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from mohh.configuration.ge import GEExperimentConfig
from mohh.core.fronts import nadir
from mohh.core.provenance import package_provenance
from mohh.core.storage import (
    replace_text,
    write_new_bytes,
    write_new_text,
    write_status_line,
)
from mohh.evaluation.contracts import EvaluationResult
from mohh.experiments.ge_operator_artifacts import publish_ge_operator_artifacts
from mohh.experiments.ge_verification import artifact_hash
from mohh.experiments.status_observability import (
    MISSING,
    compact_id_list,
    compact_values,
    id_digest,
    status_int,
    write_human_progress,
)
from mohh.indicators import hypervolume
from mohh.infrastructure.checkpoints import (
    CheckpointIdentity,
    checkpoint_state,
    save_checkpoint,
)
from mohh.infrastructure.ge_permutation_artifact import GEPermutationArtifact
from mohh.ranking._archive_arrays import consolidate
from mohh.ranking.reference import MORALES_REFERENCE_MULTIPLIER, morales_reference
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
    fields = {
        "phase": "starting",
        "generation": 0,
        "target": getattr(config.search, "generations", "-"),
        "generation_percent": "0.0",
        "population": getattr(config.search, "population_size", "-"),
        "best_id": "-",
        "best_score": "-",
        "best_rank": "-",
        "ranking_indicator": "hypervolume",
        "evaluation_progress": "0 / - cells",
        "evaluation_percent": "0.0",
        "evaluation_remaining": "-",
        "cohort_size": "0",
        "hv_zero_summary": "-",
        "degenerate_summary": "-",
        "ranking_scope": "current_cohort_only",
        "reference_multiplier": str(MORALES_REFERENCE_MULTIPLIER),
        "reference_source": "cohort",
        "best_phenotype": "-",
    }
    write_status_line(output / "progress.status.txt", fields)
    write_human_progress(output, fields, kind="ge")
    replace_text(
        output / "progress.txt",
        (output / "progress.view.txt").read_text(encoding="utf-8"),
    )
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
            "points": int(front.shape[0]) if hasattr(front, "shape") else len(front),
            "objectives": int(front.shape[1]) if hasattr(front, "shape") else 0,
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
        tracker = CostTracker(directory, progress_filename="progress.costs.txt")
        _GE_COSTS[key] = tracker
    tracker.record(
        0,
        objective_evaluations=int(result.evaluations),
        note=(
            f"candidate={result.candidate_id} "
            f"evaluated={state['evaluated']} total_evaluations={state['evaluations']}"
        ),
    )


def publish_checkpoint(
    directory: Path, identity: CheckpointIdentity, snapshot: GEGenerationSnapshot
) -> tuple[int, str]:
    path = directory / "checkpoints" / f"generation-{snapshot.generation:04}.json"
    digest = save_checkpoint(path, identity=identity, state=checkpoint_state(snapshot))
    _record_ge_cost(directory, snapshot)
    return snapshot.generation, digest


_GE_COSTS: dict[str, Any] = {}


def _record_ge_cost(directory: Path, snapshot: GEGenerationSnapshot) -> None:
    """Append costs and always publish the human-readable GE progress."""
    evaluations = 0
    cohort_entries = int(getattr(snapshot, "evaluations", 0) or 0)
    state = getattr(snapshot, "evaluation_state", None)
    if isinstance(state, Mapping):
        evaluations = int(state.get("evaluation_count", 0))
    else:
        evaluations = cohort_entries
    population = getattr(snapshot, "population", ()) or ()
    try:
        from mohh.core.costs import CostTracker

        key = str(directory.resolve())
        tracker = _GE_COSTS.get(key)
        if tracker is None:
            tracker = CostTracker(directory, progress_filename="progress.costs.txt")
            _GE_COSTS[key] = tracker
        best_id = getattr(population[0], "candidate_id", "") if population else ""
        tracker.record(
            int(snapshot.generation),
            objective_evaluations=evaluations,
            note=f"best={best_id} cohort_entries={cohort_entries}",
        )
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
    except Exception:  # noqa: BLE001 - observability must never fail a search
        pass
    finally:
        # A telemetry failure must not hide the checkpoint monitor.
        try:
            _write_ge_progress_status(directory, snapshot, evaluations)
        except Exception:  # noqa: BLE001 - observability must never fail a search
            pass


def _ge_diagnostic_fields(state: Mapping[str, object] | None) -> dict[str, str]:
    """Derive read-only nadir/HV diagnostics from the evaluator state."""
    if not isinstance(state, Mapping):
        return {}
    archives = state.get("archives")
    active = state.get("active_cohort", ())
    if not isinstance(archives, Mapping) or not isinstance(active, (list, tuple)):
        return {}
    cohort = tuple(str(item) for item in active)
    context = state.get("context")
    instance_ids: tuple[str, ...] = ()
    if isinstance(context, Mapping):
        instance_ids = tuple(str(item) for item in context.get("instance_ids", ()))
    archive_sizes: list[int] = []
    archive_nadirs: list[str] = []
    cohort_nadirs: list[str] = []
    zero_counts: list[str] = []
    zero_instances = 0
    zero_candidates = 0
    degenerate_instances = 0
    progress: list[str] = []
    indicator = str(state.get("ranking_indicator", "-"))
    for instance_id in instance_ids:
        archive = archives.get(instance_id)
        if not isinstance(archive, Mapping):
            continue
        fronts = archive.get("fronts")
        if not isinstance(fronts, Mapping):
            continue
        archive_sizes.append(status_int({"n": len(fronts)}, "n"))
        archive_nadirs.append(compact_values(archive.get("nadir")))
        cohort_fronts = [fronts[item] for item in cohort if item in fronts]
        consolidated = None
        if cohort_fronts:
            consolidated = consolidate(
                [np.asarray(item, dtype=np.float64) for item in cohort_fronts]
            )
            cohort_nadirs.append(compact_values(nadir(consolidated)))
            if consolidated.shape[0] and np.any(np.ptp(consolidated, axis=0) == 0):
                degenerate_instances += 1
        else:
            cohort_nadirs.append(MISSING)
        progress.extend(f"{item}:{1 if item in fronts else 0}" for item in cohort)
        if indicator == "hypervolume" and consolidated is not None:
            reference = morales_reference(nadir(consolidated))
            zeros = sum(
                1
                for front in cohort_fronts
                if hypervolume(np.asarray(front, dtype=np.float64), reference) == 0.0
            )
            zero_counts.append(str(zeros))
            zero_candidates += zeros
            zero_instances += int(zeros > 0)
        else:
            zero_counts.append(MISSING)
    total_cells = len(instance_ids) * len(cohort)
    completed_cells = sum(int(item.rsplit(":", 1)[1]) for item in progress)
    return {
        "archive_size": compact_values(archive_sizes),
        "archive_nadir": ";".join(archive_nadirs) or MISSING,
        "cohort_nadir": ";".join(cohort_nadirs) or MISSING,
        "hv_zero_count": ";".join(zero_counts) or MISSING,
        "hv_zero_summary": (f"{zero_candidates} candidates/{zero_instances} instances"),
        "degenerate_summary": f"{degenerate_instances} instances",
        "evaluation_progress": (
            f"{completed_cells} / {total_cells} cells"
            if instance_ids and cohort
            else MISSING
        ),
        "evaluation_percent": (
            f"{100.0 * completed_cells / total_cells:.1f}"
            if total_cells
            else MISSING
        ),
        "evaluation_remaining": str(max(total_cells - completed_cells, 0))
        if total_cells
        else MISSING,
        "cohort_size": str(len(cohort)),
        "active_cohort": compact_id_list(cohort),
        "active_cohort_sha256": id_digest(cohort),
    }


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
        state.get("ranking_indicator", "-") if isinstance(state, Mapping) else "-"
    )
    best_id = getattr(best, "candidate_id", "-") if best is not None else "-"
    best_fitness = getattr(best, "fitness", "-") if best is not None else "-"
    genome = getattr(best, "genome", ()) if best is not None else ()
    phenotype = (
        getattr(getattr(best, "mapping", None), "phenotype", ())
        if best is not None
        else ()
    )
    best_phenotype = compact_values(phenotype)
    best_operator_sha256 = MISSING
    if phenotype:
        try:
            best_operator_sha256 = GEPermutationArtifact.create(
                tuple(phenotype)
            ).artifact_sha256
        except Exception:
            best_operator_sha256 = MISSING
    fields = {
        "phase": "completed" if generation >= int(target) else "running",
        "generation": generation,
        "target": target,
        "generation_percent": (
            f"{100.0 * generation / int(target):.1f}"
            if str(target).isdigit() and int(target) > 0
            else MISSING
        ),
        "population": len(population),
        "best_id": best_id,
        "best_genome": ",".join(str(codon) for codon in genome) or "-",
        "best_phenotype": best_phenotype,
        "best_operator_sha256": best_operator_sha256,
        "best_rank": 1 if best is not None else "-",
        "best_score": best_fitness,
        "ranking_indicator": indicator,
        "evaluations": evaluations,
        "cohort_entries": getattr(snapshot, "evaluations", 0),
        "reference_multiplier": str(MORALES_REFERENCE_MULTIPLIER),
        "reference_source": "cohort",
        "ranking_scope": "current_cohort_only",
    }
    # Diagnostic fields are optional; the status line still publishes.
    try:
        fields.update(_ge_diagnostic_fields(state))
    except Exception:  # nosec B110
        pass
    write_status_line(
        directory / "progress.status.txt",
        fields,
    )
    write_human_progress(directory, fields, kind="ge")
    # GE's public monitor is progress.txt; keep cost samples separately.
    view = (directory / "progress.view.txt").read_text(encoding="utf-8")
    replace_text(directory / "progress.txt", view)


def publish_run(directory: Path, payload: dict[str, Any]) -> Path:
    result = payload.get("result")
    if not isinstance(result, dict):
        raise ValueError("GE run payload is missing its result")
    publish_ge_operator_artifacts(directory, result)
    tracker = _GE_COSTS.get(str(directory.resolve()))
    if tracker is not None:
        tracker.write_summary()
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
