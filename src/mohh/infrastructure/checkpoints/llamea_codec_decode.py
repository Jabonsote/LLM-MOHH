"""Decode versioned LLaMEA checkpoint payloads into search state."""

from collections.abc import Mapping
from typing import Literal, cast

from mohh.infrastructure.checkpoints.llamea_codec_types import (
    LEGACY_STATE_SCHEMA,
    OLDER_STATE_SCHEMA,
    OLDEST_STATE_SCHEMA,
    PREVIOUS_STATE_SCHEMA,
    STATE_SCHEMA,
    Candidate,
    CandidateDecoder,
    validate_candidate_codec,
)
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


def decode_state_payload(
    payload: Mapping[str, object], decode_candidate: CandidateDecoder[Candidate]
) -> LLaMEASearchState[Candidate]:
    """Validate one supported schema and rebuild the search state."""
    decode_candidate = validate_candidate_codec(decode_candidate)
    schema = _validate_schema(payload)
    try:
        feedback = tuple(
            _read_feedback(item) for item in read_list(payload, "feedback")
        )
        evaluator_state = _optional_mapping(payload, "evaluator_state", "evaluator")
        generation_state = _optional_mapping(payload, "generation_state", "generator")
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
                LEGACY_STATE_SCHEMA,
                OLDER_STATE_SCHEMA,
                PREVIOUS_STATE_SCHEMA,
                STATE_SCHEMA,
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
            if schema in (OLDER_STATE_SCHEMA, PREVIOUS_STATE_SCHEMA, STATE_SCHEMA)
            else 0,
            failures,
            read_int(payload, "proposal_strategy_seed")
            if schema == STATE_SCHEMA
            and payload.get("proposal_strategy_seed") is not None
            else None,
        )
    except (KeyError, TypeError) as error:
        raise ValueError("LLaMEA checkpoint state is incomplete") from error


def _validate_schema(payload: Mapping[str, object]) -> object:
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
    schema = payload.get("schema")
    supported = {
        OLDEST_STATE_SCHEMA: base_keys,
        LEGACY_STATE_SCHEMA: retry_keys,
        OLDER_STATE_SCHEMA: retry_keys,
        PREVIOUS_STATE_SCHEMA: retry_keys,
        STATE_SCHEMA: current_keys,
    }
    if schema not in supported or set(payload) != supported[schema]:
        raise ValueError("LLaMEA checkpoint state has an invalid structure")
    return schema


def _optional_mapping(
    payload: Mapping[str, object], key: str, label: str
) -> Mapping[str, object] | None:
    value = payload.get(key)
    if value is not None and not isinstance(value, Mapping):
        raise ValueError(f"LLaMEA {label} checkpoint must be an object")
    return value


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
