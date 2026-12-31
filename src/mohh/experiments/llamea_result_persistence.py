"""Persist the completed LLaMEA search result."""

from collections.abc import Mapping

from mohh.core.storage import json_bytes
from mohh.experiments.store import ExperimentRun
from mohh.infrastructure.permutation_source_artifact import (
    PermutationSourceArtifact,
)
from mohh.search.llamea.feedback import FeedbackArtifact
from mohh.search.llamea.history_trace import Trace
from mohh.search.llamea.individuals import individual_records, records_payload
from mohh.search.llamea.models import LLaMEAResult


def persist_result(
    run: ExperimentRun,
    result: LLaMEAResult[PermutationSourceArtifact],
) -> None:
    """Save the immutable summary of the completed LLaMEA search."""
    state = result.checkpoint_state
    generation = state.generation_state if state else None
    notes = (generation or {}).get("proposal_notes", ())
    if not isinstance(notes, (tuple, list, Trace)):
        raise ValueError("invalid proposal notes")
    _persist_individuals(run, result)
    selection = _historical_selection_payload(result)
    best_iteration = max(
        (index for index, accepted in enumerate(result.accepted, 1) if accepted),
        default=0,
    )
    best_score = result.scores[best_iteration]
    if selection is not None:
        _persist_tournament_operators(run, result)
        run.write_artifact("results", "final-selection.json", json_bytes(selection))
    run.write_artifact(
        "results",
        "llamea-result.json",
        json_bytes(
            {
                "schema": "llamea-result-2",
                "iterations": result.iterations,
                "target_iterations": result.target_iterations,
                "proposal_strategy_seed": (
                    result.checkpoint_state.proposal_strategy_seed
                    if result.checkpoint_state is not None
                    else None
                ),
                "proposal_generation": _proposal_contexts(result),
                "proposal_notes": [dict(item) for item in notes],
                "scores": list(result.scores),
                "accepted": list(result.accepted),
                "incumbent_id": result.incumbent_id,
                "incumbent_iteration": max(
                    (i for i, accepted in enumerate(result.accepted, 1) if accepted),
                    default=0,
                ),
                "best_score": best_score,
                "best_iteration": best_iteration,
                "best_score_scope": "incumbent_proposal_cohort_at_last_acceptance",
                "score_scope": "local_cohort",
                "incumbent_sha256": result.incumbent.artifact_sha256,
                "proposals": [item.artifact_sha256 for item in result.proposals],
                "feedback": [_feedback_payload(item) for item in result.feedback],
                "historical_selection": selection,
                "selected_operator_sha256": (
                    selection.get("best_artifact_sha256") if selection else None
                ),
            }
        ),
    )


def _feedback_payload(item: FeedbackArtifact) -> dict[str, object]:
    payload: dict[str, object] = {
        "policy": item.policy,
        "context_id": item.context_id,
        "values": dict(item.values),
        "reason": item.reason,
        "repair_stage": item.repair_stage,
        "repair_cause_type": item.repair_cause_type,
    }
    extra = {
        "incumbent_change": item.incumbent_change,
        "rejected_decisions": list(item.rejected_decisions),
        "competitive_change": item.competitive_change,
    }
    payload.update({key: value for key, value in extra.items() if value})
    return payload


def _persist_tournament_operators(
    run: ExperimentRun,
    result: LLaMEAResult[PermutationSourceArtifact],
) -> None:
    """Expose the final LLaMEA tournament best under a stable path."""
    ranking = result.historical_selection_ranking
    candidates = dict(result.historical_selection_candidates)
    if ranking is None or not candidates:
        return
    ordered = sorted(
        ranking.candidate_ids, key=lambda item: (ranking.ranks[item], item)
    )
    best = ordered[0]
    artifact = candidates[best]
    run.write_artifact(
        "operators",
        "tournament-best.py",
        artifact.source.encode("utf-8"),
    )
    run.write_artifact(
        "operators",
        "tournament-best.json",
        json_bytes(
            {
                "candidate_id": best,
                "artifact_sha256": artifact.artifact_sha256,
                "source_sha256": artifact.source_sha256,
                "rank": ranking.ranks[best],
                "mean_rank": ranking.fitness[best],
                "reference": "1.1 x nadir(CNDF(finalists))",
                "fronts_reused": True,
                "reevaluation": False,
            }
        ),
    )


def _historical_selection_payload(
    result: LLaMEAResult[PermutationSourceArtifact],
) -> dict[str, object] | None:
    ranking = result.historical_selection_ranking
    candidates = dict(result.historical_selection_candidates)
    if ranking is None:
        return None
    ordered = sorted(
        ranking.candidate_ids, key=lambda item: (ranking.ranks[item], item)
    )
    if not ordered or set(ordered) != set(candidates):
        raise ValueError("LLaMEA historical selection candidates are inconsistent")
    best = ordered[0]
    return {
        "schema": "llamea-historical-selection-1",
        "candidate_ids": ordered,
        "ranks": {candidate: ranking.ranks[candidate] for candidate in ordered},
        "mean_ranks": {candidate: ranking.fitness[candidate] for candidate in ordered},
        "indicator": ranking.indicator,
        "instance_ranks": {
            instance: dict(values)
            for instance, values in ranking.instance_ranks.items()
        },
        "instance_indicator_values": {
            instance: dict(values)
            for instance, values in ranking.instance_indicator_values.items()
        },
        "instance_nadirs": {
            instance: value.tolist()
            for instance, value in ranking.instance_nadirs.items()
        },
        "reference": "1.1 x nadir(CNDF(finalists))",
        "selection": "accepted-per-iteration",
        "fronts_reused": True,
        "reevaluation": False,
        "best_id": best,
        "best_artifact_sha256": candidates[best].artifact_sha256,
        "candidates": [
            {
                "candidate_id": candidate,
                "artifact_sha256": candidates[candidate].artifact_sha256,
                "source_sha256": candidates[candidate].source_sha256,
                "rank": ranking.ranks[candidate],
                "mean_rank": ranking.fitness[candidate],
            }
            for candidate in ordered
        ],
    }


def _persist_individuals(
    run: ExperimentRun,
    result: LLaMEAResult[PermutationSourceArtifact],
) -> None:
    """Write the generation-ordered individual registry for later analysis."""
    records = individual_records(
        "llamea:initial",
        _initial_artifact(result),
        _initial_source(result),
        result.scores[0],
        result.proposals,
        result.scores,
        result.accepted,
    )
    run.write_artifact(
        "results", "individuals.json", json_bytes(records_payload(records))
    )


def _initial_candidate(
    result: LLaMEAResult[PermutationSourceArtifact],
) -> PermutationSourceArtifact | None:
    state = result.checkpoint_state
    candidate = state.initial_candidate if state is not None else None
    return candidate if isinstance(candidate, PermutationSourceArtifact) else None


def _initial_artifact(result: LLaMEAResult[PermutationSourceArtifact]) -> str:
    candidate = _initial_candidate(result)
    return candidate.artifact_sha256 if candidate is not None else ""


def _initial_source(result: LLaMEAResult[PermutationSourceArtifact]) -> str:
    candidate = _initial_candidate(result)
    return candidate.source_sha256 if candidate is not None else ""


def _proposal_contexts(
    result: LLaMEAResult[PermutationSourceArtifact],
) -> list[dict[str, object]]:
    state = (
        result.checkpoint_state.generation_state
        if result.checkpoint_state is not None
        else None
    )
    if state is None:
        return []
    contexts = state.get("proposal_contexts", ())
    if not isinstance(contexts, (tuple, list, Trace)):
        raise ValueError("LLaMEA proposal context trace must be a sequence")
    expected = {
        "iteration",
        "strategy",
        "prompt_source_candidate_id",
        "prompt_source_fingerprint",
        "compared_incumbent_id",
        "compared_incumbent_fingerprint",
    }
    if any(
        not isinstance(item, Mapping)
        or not expected <= set(item)
        or set(item) - expected - {"targeting_family", "prior_source"}
        for item in contexts
    ):
        raise ValueError("LLaMEA proposal context trace is invalid")
    if (
        result.checkpoint_state is not None
        and result.checkpoint_state.proposal_strategy_seed is not None
        and len(contexts) != result.iterations
    ):
        raise ValueError("LLaMEA proposal context trace is incomplete")
    return [dict(item) for item in contexts]
