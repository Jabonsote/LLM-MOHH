"""JSON payload codec for LLaMEA checkpoint state."""

from collections.abc import Callable, Mapping
from typing import Any, Literal, TypeVar, cast

from mohh.infrastructure.checkpoints.codec import json_value
from mohh.infrastructure.checkpoints.values import (
    boolean,
    finite_float,
    read_bool,
    read_float,
    read_int,
    read_list,
    read_string,
    string,
)
from mohh.search.llamea.feedback import FeedbackArtifact
from mohh.search.llamea.state import LLaMEASearchState, ProposalGenerationFailure

Candidate = TypeVar("Candidate")
CandidateEncoder = Callable[[Candidate], object]
CandidateDecoder = Callable[[object], Candidate]
_STATE_SCHEMA = "llamea-search-state-7"
_PREVIOUS_STATE_SCHEMA = "llamea-search-state-6"
_OLDER_STATE_SCHEMA = "llamea-search-state-5"
_LEGACY_STATE_SCHEMA = "llamea-search-state-4"
_OLDEST_STATE_SCHEMA = "llamea-search-state-3"


def encode_state_payload(
    state: LLaMEASearchState[Candidate], encode_candidate: CandidateEncoder[Candidate]
) -> dict[str, Any]:
    encode_candidate = _validate_candidate_codec(encode_candidate)
    return {
        "schema": _STATE_SCHEMA,
        "target_iterations": state.target_iterations,
        "accept_equal": state.accept_equal,
        "initial_candidate": json_value(encode_candidate(state.initial_candidate)),
        "initial_fingerprint": state.initial_fingerprint,
        "completed_iterations": state.completed_iterations,
        "incumbent": json_value(encode_candidate(state.incumbent)),
        "incumbent_id": state.incumbent_id,
        "incumbent_score": state.incumbent_score,
        "candidate_fingerprints": list(state.candidate_fingerprints),
        "scores": list(state.scores),
        "accepted": list(state.accepted),
        "proposals": [json_value(encode_candidate(item)) for item in state.proposals],
        "feedback": [
            {
                "policy": item.policy,
                "context_id": item.context_id,
                "values": dict(item.values),
                "reason": item.reason,
                "repair_stage": item.repair_stage,
                "repair_cause_type": item.repair_cause_type,
            }
            for item in state.feedback
        ],
        "evaluator_state": json_value(state.evaluator_state),
        "generation_state": json_value(state.generation_state),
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
            for item in state.generation_failures
        ],
        "proposal_strategy_seed": state.proposal_strategy_seed,
    }


def decode_state_payload(
    payload: Mapping[str, object], decode_candidate: CandidateDecoder[Candidate]
) -> LLaMEASearchState[Candidate]:
    decode_candidate = _validate_candidate_codec(decode_candidate)
    base_keys = {
        "schema",
        "target_iterations",
        "accept_equal",
        "initial_candidate",
        "initial_fingerprint",
        "completed_iterations",
        "incumbent",
        "incumbent_id",
        "incumbent_score",
        "candidate_fingerprints",
        "scores",
        "accepted",
        "proposals",
        "feedback",
        "evaluator_state",
        "generation_state",
    }
    retry_keys = base_keys | {"generation_retries", "generation_failures"}
    current_keys = retry_keys | {"proposal_strategy_seed"}
    previous_keys = retry_keys
    older_keys = retry_keys
    legacy_keys = retry_keys
    oldest_keys = base_keys
    schema = payload.get("schema")
    if (
        (schema == _OLDEST_STATE_SCHEMA and set(payload) != oldest_keys)
        or (schema == _LEGACY_STATE_SCHEMA and set(payload) != legacy_keys)
        or (schema == _OLDER_STATE_SCHEMA and set(payload) != older_keys)
        or (schema == _PREVIOUS_STATE_SCHEMA and set(payload) != previous_keys)
        or (schema == _STATE_SCHEMA and set(payload) != current_keys)
        or schema
        not in (
            _OLDEST_STATE_SCHEMA,
            _LEGACY_STATE_SCHEMA,
            _OLDER_STATE_SCHEMA,
            _PREVIOUS_STATE_SCHEMA,
            _STATE_SCHEMA,
        )
    ):
        raise ValueError("LLaMEA checkpoint state has an invalid structure")
    try:
        feedback = tuple(
            _read_feedback(item) for item in read_list(payload, "feedback")
        )
        evaluator_state = payload.get("evaluator_state")
        if evaluator_state is not None and not isinstance(evaluator_state, Mapping):
            raise ValueError("LLaMEA evaluator checkpoint must be an object")
        generation_state = payload.get("generation_state")
        if generation_state is not None and not isinstance(generation_state, Mapping):
            raise ValueError("LLaMEA generator checkpoint must be an object")
        fingerprints = read_list(payload, "candidate_fingerprints")
        scores = read_list(payload, "scores")
        accepted = read_list(payload, "accepted")
        proposals = read_list(payload, "proposals")
        failures = (
            tuple(
                _read_failure(item)
                for item in read_list(payload, "generation_failures")
            )
            if schema
            in (
                _LEGACY_STATE_SCHEMA,
                _OLDER_STATE_SCHEMA,
                _PREVIOUS_STATE_SCHEMA,
                _STATE_SCHEMA,
            )
            else ()
        )
        return LLaMEASearchState(
            read_int(payload, "target_iterations"),
            read_bool(payload, "accept_equal"),
            decode_candidate(payload["initial_candidate"]),
            read_string(payload, "initial_fingerprint"),
            read_int(payload, "completed_iterations"),
            decode_candidate(payload["incumbent"]),
            read_string(payload, "incumbent_id"),
            read_float(payload, "incumbent_score"),
            tuple(string(item) for item in fingerprints),
            tuple(finite_float(item) for item in scores),
            tuple(boolean(item) for item in accepted),
            tuple(decode_candidate(item) for item in proposals),
            feedback,
            evaluator_state,
            generation_state,
            read_int(payload, "generation_retries")
            if schema
            in (
                _OLDER_STATE_SCHEMA,
                _PREVIOUS_STATE_SCHEMA,
                _STATE_SCHEMA,
            )
            else 0,
            failures,
            read_int(payload, "proposal_strategy_seed")
            if schema == _STATE_SCHEMA
            and payload.get("proposal_strategy_seed") is not None
            else None,
        )
    except (KeyError, TypeError) as error:
        raise ValueError("LLaMEA checkpoint state is incomplete") from error


def _read_feedback(payload: object) -> FeedbackArtifact:
    if not isinstance(payload, Mapping):
        raise ValueError("LLaMEA checkpoint feedback is invalid")
    values = payload.get("values")
    if not isinstance(values, Mapping):
        raise ValueError("LLaMEA checkpoint feedback values are invalid")
    legacy_keys = {"policy", "context_id", "values", "reason"}
    repair_keys = legacy_keys | {"repair_stage", "repair_cause_type"}
    if set(payload) not in (legacy_keys, repair_keys) or any(
        not isinstance(key, str) for key in values
    ):
        raise ValueError("LLaMEA checkpoint feedback structure is invalid")
    policy = payload.get("policy")
    if policy not in ("disabled", "ranking"):
        raise ValueError("LLaMEA checkpoint feedback policy is invalid")
    return FeedbackArtifact(
        cast(Literal["disabled", "ranking"], policy),
        payload.get("context_id"),
        {key: finite_float(value) for key, value in values.items()},
        payload.get("reason"),
        payload.get("repair_stage"),
        payload.get("repair_cause_type"),
    )


def _read_failure(payload: object) -> ProposalGenerationFailure:
    expected_keys = {
        "iteration",
        "retry",
        "stage",
        "cause_type",
        "request_id",
        "response_received",
    }
    if not isinstance(payload, Mapping) or set(payload) not in (
        expected_keys,
        expected_keys | {"retryable"},
    ):
        raise ValueError("LLaMEA checkpoint proposal failure is invalid")
    stage = payload.get("stage")
    if stage not in ("validation", "parsing", "provider"):
        raise ValueError("LLaMEA checkpoint proposal failure stage is invalid")
    return ProposalGenerationFailure(
        read_int(payload, "iteration"),
        read_int(payload, "retry"),
        cast(Literal["validation", "parsing", "provider"], stage),
        read_string(payload, "cause_type"),
        _optional_string(payload.get("request_id")),
        read_bool(payload, "response_received"),
        _optional_bool(payload.get("retryable")),
    )


def _optional_string(value: object) -> str | None:
    if value is None:
        return None
    return string(value)


def _optional_bool(value: object) -> bool | None:
    if value is None:
        return None
    return read_bool({"value": value}, "value")


def _validate_candidate_codec(codec: object) -> Any:
    if not callable(codec):
        raise ValueError("LLaMEA checkpoint candidate codec must be callable")
    return codec
