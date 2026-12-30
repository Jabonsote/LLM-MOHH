"""Persistence helpers for configured LLaMEA experiments."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mohh.configuration.llamea import LLaMEAExperimentConfig
from mohh.core.storage import json_bytes, replace_text
from mohh.experiments.status_observability import (
    MISSING,
    classify_failures,
    derive_accept_reason,
    failure_count,
    relative_artifact_path,
    source_preview,
    write_human_progress,
)
from mohh.experiments.store import ExperimentRun
from mohh.infrastructure.checkpoints.llamea_delta import CheckpointSeries
from mohh.infrastructure.permutation_source_artifact import (
    PermutationSourceArtifact,
)
from mohh.search.llamea.history_trace import Trace
from mohh.search.llamea.priors import PriorScreening
from mohh.search.llamea.state import LLaMEASearchState


def write_progress_status(
    run: ExperimentRun,
    state: LLaMEASearchState[PermutationSourceArtifact],
    *,
    target_iterations: int,
    ranking_snapshot: object | None = None,
    previous_incumbent_id: str | None = None,
    extra_fields: Mapping[str, object] | None = None,
    operator_progress: object | None = None,
) -> None:
    """Publish a compact, atomically replaced LLaMEA progress line.

    The file is intentionally a single human-readable status record so a
    cluster user can monitor it with ``tail -f`` without parsing checkpoints.
    Ranking data is read from the evaluator's latest cohort snapshot and is
    observability only; it never changes the search decision.
    """
    completed = state.completed_iterations
    proposal = state.proposals[-1] if state.proposals else None
    proposal_id = f"llamea:proposal:{completed}" if proposal is not None else "-"
    family = state.operator_families[-1] if state.operator_families else "initial"
    accepted = state.accepted[-1] if state.accepted else True
    operator_file = "-"
    operator_sha256 = "-"
    if proposal is not None:
        operator_sha256 = proposal.source_sha256
        operator_file = f"operators/generation-{completed:04d}/{operator_sha256}.py"
    if completed == 0 and proposal is None:
        operator_id = state.incumbent_id
        operator_file = (
            "operators/generation-0000/" + state.incumbent.source_sha256 + ".py"
        )
        operator_sha256 = state.incumbent.source_sha256
    else:
        operator_id = proposal_id
    comparison_incumbent_id = previous_incumbent_id or state.incumbent_id

    ranks: Mapping[str, object] = {}
    fitness: Mapping[str, object] = {}
    indicator = "-"
    snapshot_id = "-"
    if ranking_snapshot is not None:
        ranks = getattr(ranking_snapshot, "ranks", {}) or {}
        fitness = getattr(ranking_snapshot, "fitness", {}) or {}
        indicator = str(getattr(ranking_snapshot, "indicator", "-"))
        snapshot_id = str(getattr(ranking_snapshot, "snapshot_id", "-"))

    evaluations = state.evaluator_state or {}
    objective_evaluations = evaluations.get("objective_evaluations", 0)
    fields = {
        "phase": "completed" if completed >= target_iterations else "running",
        "generation": completed,
        "iteration": completed,
        "target": target_iterations,
        "operator_id": operator_id,
        "proposal_id": proposal_id,
        "operator_family": family,
        "operator_sha256": operator_sha256,
        "operator_file": operator_file,
        "accepted": str(bool(accepted)).lower(),
        "incumbent": state.incumbent_id,
        "incumbent_id": state.incumbent_id,
        "comparison_incumbent_id": comparison_incumbent_id,
        "incumbent_score": state.incumbent_score,
        "incumbent_rank": ranks.get(state.incumbent_id, "-"),
        "proposal_score": (
            fitness.get(proposal_id, "-") if proposal is not None else "-"
        ),
        "proposal_rank": ranks.get(proposal_id, "-") if proposal is not None else "-",
        "ranking_delta": _ranking_delta(
            fitness.get(comparison_incumbent_id), fitness.get(proposal_id)
        ),
        "ranking_direction": _ranking_direction(
            fitness.get(comparison_incumbent_id), fitness.get(proposal_id)
        ),
        "ranking_scope": "current_cohort_only",
        "indicator": indicator,
        "ranking_snapshot": snapshot_id,
        "objective_evaluations": objective_evaluations,
        "generation_failures": len(state.generation_failures),
    }
    preview_source = proposal if proposal is not None else state.incumbent
    grouped_failures = classify_failures(state.generation_failures)
    fields.update(
        {
            "best_file": relative_artifact_path(run.directory, "operators", "best.py"),
            "best_sha256": state.incumbent.source_sha256,
            "best_artifact_sha256": state.incumbent.artifact_sha256,
            "source_preview": source_preview(preview_source),
            "failure_counts": ";".join(
                f"{key}:{value}" for key, value in grouped_failures.items()
            )
            or "-",
            "sandbox_errors": failure_count(grouped_failures, "sandbox"),
            "compile_errors": failure_count(
                grouped_failures, "syntax", "invalidproposal", "parsing"
            ),
            "accept_reason": derive_accept_reason(state, state.scores),
            "incumbent_changed": str(
                previous_incumbent_id is not None
                and previous_incumbent_id != state.incumbent_id
            ).lower(),
        }
    )
    if extra_fields:
        fields.update(
            {key: _status_value(value) for key, value in extra_fields.items()}
        )
    fields["operator_progress"] = (
        operator_progress(operator_id)
        if callable(operator_progress)
        else _operator_progress(run.directory, operator_id, state.evaluator_state)
    )
    line = " ".join(f"{key}={_status_value(value)}" for key, value in fields.items())
    path = run.directory / "progress.status.txt"
    replace_text(path, line + "\n")
    write_human_progress(run.directory, fields, kind="llm")
    mirror_progress_views(run)


def mirror_progress_views(run: ExperimentRun) -> None:
    """Expose the latest human progress at the seed output root."""
    view_path = run.directory / "progress.view.txt"
    if not view_path.is_file():
        return
    try:
        text = view_path.read_text(encoding="utf-8")
        root = run.directory.parents[2]
        if not root.name.startswith("seed-"):
            return
        replace_text(root / "progress.txt", text)
        replace_text(root / "progress.view.txt", text)
    except (IndexError, OSError):
        return


def _operator_progress(
    directory: Path, operator_id: str, _evaluator_state: Mapping[str, object] | None
) -> str:
    """Show completed cells for the current operator without hiding the raw count."""
    try:
        payload = json.loads(
            (directory / "evaluation-progress.json").read_text(encoding="utf-8")
        )
        cells = [
            item
            for item in payload.get("cells", ())
            if item.get("candidate_id") == operator_id
        ]
        total = len(cells)
        done = sum(item.get("status") in ("completed", "cached") for item in cells)
        remaining = max(total - done, 0)
        percent = 100.0 * done / total if total else 0.0
        return f"{done}/{total} ({percent:.1f}%) remaining={remaining}"
    except (FileNotFoundError, OSError, KeyError, TypeError, json.JSONDecodeError):
        return MISSING


def _ranking_delta(incumbent: object, proposal: object) -> object:
    if isinstance(incumbent, (int, float)) and isinstance(proposal, (int, float)):
        return f"{float(proposal) - float(incumbent):+.6g}"
    return MISSING


def _ranking_direction(incumbent: object, proposal: object) -> str:
    if not isinstance(incumbent, (int, float)) or not isinstance(
        proposal, (int, float)
    ):
        return MISSING
    delta = float(proposal) - float(incumbent)
    if delta < 0:
        return "proposal_better"
    if delta > 0:
        return "proposal_worse"
    return "proposal_tied"


def _status_value(value: object) -> str:
    """Render one status value without allowing whitespace into the record."""
    text = str(value)
    return text.replace("\n", "\\n").replace("\r", "\\r").replace(" ", "_")


def persist_configured_provenance(
    run: ExperimentRun,
    config: LLaMEAExperimentConfig,
    provenance: Mapping[str, Any],
) -> None:
    """Save the effective run context as an immutable raw artifact."""
    run.write_artifact(
        "raw",
        "resolved-run.json",
        json_bytes(
            {
                "schema": "llamea-run-1",
                "dataset_split": config.dataset_split,
                "context_id": config.context_id,
                "seed": config.seed,
                "provenance": dict(provenance),
            }
        ),
    )


def persist_operator(
    run: ExperimentRun,
    artifact: PermutationSourceArtifact,
    *,
    generation: int = 0,
) -> None:
    """Store an operator under its generation-scoped directory."""
    if type(generation) is not int or generation < 0:
        raise ValueError("operator generation must be a non-negative integer")
    directory = f"generation-{generation:04d}"
    run.write_artifact(
        "operators",
        f"{directory}/{artifact.source_sha256}.py",
        artifact.source.encode("utf-8"),
    )
    run.write_artifact(
        "operators",
        f"{directory}/{artifact.artifact_sha256}.json",
        json_bytes(artifact.to_payload()),
    )


def persist_prior_screening(
    run: ExperimentRun,
    screening: PriorScreening[PermutationSourceArtifact],
    objective_evaluations: int,
) -> None:
    """Persist joint prior scores and their shared ranking context."""
    if type(objective_evaluations) is not int or objective_evaluations < 0:
        raise ValueError("prior screening evaluation count must be non-negative")
    run.write_artifact(
        "events",
        "strong-prior-screening.json",
        json_bytes(
            {
                "schema": "llamea-prior-screening-1",
                "snapshot_id": screening.snapshot_id,
                "selected_candidate_id": screening.selected_candidate_id,
                "selected_fingerprint": screening.selected_fingerprint,
                "objective_evaluations": objective_evaluations,
                "evaluations": [
                    {
                        "candidate_id": item.candidate_id,
                        "fingerprint": item.fingerprint,
                        "score": item.score,
                        "selected": (
                            item.candidate_id == screening.selected_candidate_id
                        ),
                    }
                    for item in screening.evaluations
                ],
            }
        ),
    )


def persist_state_sources(
    run: ExperimentRun,
    state: LLaMEASearchState[PermutationSourceArtifact],
    *,
    start: int = 0,
) -> None:
    """Ensure every source referenced by a checkpoint is persisted.

    Every operator is stored below ``operators/generation-XXXX/`` as
    ``<source_sha256>.py`` plus its structured ``<artifact_sha256>.json``
    record. The current best
    (incumbent) is additionally mirrored to ``best.py`` and updated whenever
    the incumbent changes, so it is always trivial to locate and import.
    """
    for generation in range(start, len(state.proposals) + 1):
        candidate = (
            state.initial_candidate
            if generation == 0
            else state.proposals[generation - 1]
        )
        persist_operator(run, _as_artifact(candidate), generation=generation)
    incumbent = state.incumbent
    if not isinstance(incumbent, PermutationSourceArtifact):
        raise TypeError("LLaMEA candidates must be permutation source artifacts")
    run.artifacts.replace("operators", "best.py", incumbent.source.encode("utf-8"))


def checkpoint_bytes(
    experiment_id: str,
    state: LLaMEASearchState[PermutationSourceArtifact],
    series: CheckpointSeries,
    *,
    final: bool,
) -> bytes:
    """Serialize a search-state checkpoint without leaving temporary files."""
    return series.boundary(
        {"experiment_id": experiment_id, "protocol_version": "llamea-source-1"},
        state,
        lambda candidate: _as_artifact(candidate).to_payload(),
        final=final,
    )


def _comparison_ranks(
    values: Mapping[str, float], iteration: int
) -> dict[str, float | None]:
    proposal_id = f"llamea:proposal:{iteration}"
    proposal = values.get(proposal_id) if len(values) == 2 else None
    incumbent = (
        next(value for key, value in values.items() if key != proposal_id)
        if proposal is not None
        else None
    )
    return {
        "incumbent_rank": incumbent,
        "proposal_rank": proposal,
        "ranking_delta": proposal - incumbent
        if proposal is not None and incumbent is not None
        else None,
    }


def persist_search_summary(
    run: ExperimentRun,
    state: LLaMEASearchState[PermutationSourceArtifact],
    *,
    target_iterations: int,
    latest_ranks: Mapping[str, float] | None = None,
) -> None:
    """Persist the consolidated progress summary for one checkpoint state.

    This is observability only: it never feeds the prompt, ranking or
    acceptance logic. Feedback at i+1 holds the comparison from i.
    """
    from collections import Counter

    sources = [
        state.initial_candidate.source,
        *(proposal.source for proposal in state.proposals),
    ]
    failures: Counter[str] = Counter()
    for failure in state.generation_failures:
        failures[f"{failure.stage}:{failure.cause_type}"] += 1
    notes = (state.generation_state or {}).get("proposal_notes", ())
    behavior_hashes = [
        note["behavior_sha256"]
        for note in notes
        if isinstance(note, Mapping) and isinstance(note.get("behavior_sha256"), str)
    ] if isinstance(notes, (tuple, list, Trace)) else []
    family_outcomes: dict[str, dict[str, int]] = {}
    for index, family in enumerate(state.operator_families):
        counts = family_outcomes.setdefault(family, {"proposals": 0, "accepted": 0})
        counts["proposals"] += 1
        if index < len(state.accepted) and state.accepted[index]:
            counts["accepted"] += 1
    summary = {
        "schema": "llamea-search-summary-1",
        "completed_iterations": state.completed_iterations,
        "target_iterations": target_iterations,
        "valid": len(state.proposals),
        "invalid": len(state.generation_failures),
        "improvements": sum(1 for accepted in state.accepted if accepted),
        "best_score": state.best_score,
        "best_iteration": state.best_iteration,
        "best_score_scope": "incumbent_proposal_cohort_at_last_acceptance",
        "incumbent_iteration": max(
            (i for i, accepted in enumerate(state.accepted, 1) if accepted),
            default=0,
        ),
        "score_scope": "local_cohort",
        "incumbent_id": state.incumbent_id,
        "failures_by_reason": dict(sorted(failures.items())),
        "operator_families": list(state.operator_families),
        "family_outcomes": dict(sorted(family_outcomes.items())),
        "behavior_diversity": {
            "profiles_recorded": len(behavior_hashes),
            "unique_profiles": len(set(behavior_hashes)),
            "duplicate_profiles": len(behavior_hashes) - len(set(behavior_hashes)),
            "coverage": len(behavior_hashes) / len(state.proposals)
            if state.proposals
            else 0.0,
        },
        # Diversity is analysis-only and is intentionally deferred until after
        # the search; computing all pairwise prefixes here grows superlinearly.
        "code_diversity": {
            "schema": "code-diversity-1",
            "deferred": True,
            "codes": len(sources),
            "unique_codes": len(set(sources)),
        },
        "timeline": [
            {
                "iteration": index + 1,
                "accepted": accepted,
                "score": state.scores[index + 1],
                **_comparison_ranks(
                    state.feedback[index + 1].values
                    if index + 1 < len(state.feedback)
                    else latest_ranks or {},
                    index + 1,
                ),
                "family": (
                    state.operator_families[index]
                    if index < len(state.operator_families)
                    else None
                ),
            }
            for index, accepted in enumerate(state.accepted)
        ],
    }
    run.artifacts.replace(
        "analysis",
        f"search-summary-{state.completed_iterations:06d}.json",
        json_bytes(summary),
    )


def persist_llm_ledger(run: ExperimentRun, ledger_path: Path | None) -> None:
    """Index the durable provider ledger in the experiment artifact store."""
    if ledger_path is None or not ledger_path.is_file():
        return
    # The provider ledger is append-only during an in-place resume.
    run.artifacts.replace("llm", ledger_path.name, ledger_path.read_bytes())


def _as_artifact(candidate: object) -> PermutationSourceArtifact:
    if not isinstance(candidate, PermutationSourceArtifact):
        raise TypeError("LLaMEA candidates must be permutation source artifacts")
    return candidate
