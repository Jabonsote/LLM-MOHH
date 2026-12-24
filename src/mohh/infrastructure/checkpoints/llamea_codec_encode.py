"""Encode LLaMEA checkpoint state as a JSON-compatible payload."""

from typing import Any

from mohh.infrastructure.checkpoints.codec import json_value
from mohh.infrastructure.checkpoints.llamea_codec_types import (
    STATE_SCHEMA,
    Candidate,
    CandidateEncoder,
    validate_candidate_codec,
)
from mohh.search.llamea.state import LLaMEASearchState


def encode_state_payload(
    state: LLaMEASearchState[Candidate],
    encode_candidate: CandidateEncoder[Candidate],
    *,
    omit_generation: bool = False,
    offsets: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Serialize the complete resumable search state."""
    encode_candidate = validate_candidate_codec(encode_candidate)
    offsets = offsets or {}
    return {
        "schema": STATE_SCHEMA,
        "target_iterations": state.target_iterations,
        "accept_equal": state.accept_equal,
        "initial_candidate": json_value(encode_candidate(state.initial_candidate)),
        "initial_fingerprint": state.initial_fingerprint,
        "completed_iterations": state.completed_iterations,
        "incumbent": json_value(encode_candidate(state.incumbent)),
        "incumbent_id": state.incumbent_id,
        "incumbent_score": state.incumbent_score,
        "candidate_fingerprints": list(
            state.candidate_fingerprints[offsets.get("candidate_fingerprints", 0) :]
        ),
        "scores": list(state.scores[offsets.get("scores", 0) :]),
        "accepted": list(state.accepted[offsets.get("accepted", 0) :]),
        "proposals": [
            json_value(encode_candidate(item))
            for item in state.proposals[offsets.get("proposals", 0) :]
        ],
        "feedback": [
            {
                "policy": item.policy,
                "context_id": item.context_id,
                "values": dict(item.values),
                "reason": item.reason,
                "repair_stage": item.repair_stage,
                "repair_cause_type": item.repair_cause_type,
                "incumbent_change": item.incumbent_change,
                "rejected_decisions": list(item.rejected_decisions),
                "competitive_change": item.competitive_change,
            }
            for item in state.feedback[offsets.get("feedback", 0) :]
        ],
        "evaluator_state": json_value(state.evaluator_state) if not offsets else None,
        "generation_state": None
        if omit_generation
        else json_value(state.generation_state),
        "generation_retries": state.generation_retries,
        "generation_failures": [
            {
                "iteration": item.iteration,
                "retry": item.retry,
                "stage": item.stage,
                "cause_type": item.cause_type,
                "request_id": item.request_id,
                "response_received": item.response_received,
                "retryable": item.retryable,
            }
            for item in state.generation_failures[
                offsets.get("generation_failures", 0) :
            ]
        ],
        "proposal_strategy_seed": state.proposal_strategy_seed,
        "operator_families": list(
            state.operator_families[offsets.get("operator_families", 0) :]
        ),
        "best_score": state.best_score,
        "best_iteration": state.best_iteration,
    }
