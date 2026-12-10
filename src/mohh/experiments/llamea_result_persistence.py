"""Persist the completed LLaMEA search result."""

from collections.abc import Mapping

from mohh.experiments.llamea_persistence import json_bytes
from mohh.experiments.store import ExperimentRun
from mohh.infrastructure.permutation_source_artifact import (
    PermutationSourceArtifact,
)
from mohh.search.llamea.individuals import individual_records, records_payload
from mohh.search.llamea.models import LLaMEAResult


def persist_result(
    run: ExperimentRun,
    result: LLaMEAResult[PermutationSourceArtifact],
) -> None:
    """Save the immutable summary of the completed LLaMEA search."""
    _persist_individuals(run, result)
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
                "scores": list(result.scores),
                "accepted": list(result.accepted),
                "incumbent_id": result.incumbent_id,
                "incumbent_sha256": result.incumbent.artifact_sha256,
                "proposals": [item.artifact_sha256 for item in result.proposals],
                "feedback": [
                    {
                        "policy": item.policy,
                        "context_id": item.context_id,
                        "values": dict(item.values),
                        "reason": item.reason,
                        "repair_stage": item.repair_stage,
                        "repair_cause_type": item.repair_cause_type,
                    }
                    for item in result.feedback
                ],
            }
        ),
    )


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
    if not isinstance(contexts, (tuple, list)):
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
