"""Decode versioned LLaMEA checkpoint payloads into search state."""

from collections.abc import Mapping

from mohh.infrastructure.checkpoints.llamea_codec_elements import (
    _read_failure,
    _read_feedback,
)
from mohh.infrastructure.checkpoints.llamea_codec_types import (
    EARLIER_STATE_SCHEMA,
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
from mohh.search.llamea.state import LLaMEASearchState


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
                EARLIER_STATE_SCHEMA,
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
            (
                None
                if payload.get("generation_retries", 0) is None
                else read_int(payload, "generation_retries")
            )
            if schema
            in (
                EARLIER_STATE_SCHEMA,
                OLDER_STATE_SCHEMA,
                PREVIOUS_STATE_SCHEMA,
                STATE_SCHEMA,
            )
            else 0,
            failures,
            read_int(payload, "proposal_strategy_seed")
            if schema in (PREVIOUS_STATE_SCHEMA, STATE_SCHEMA)
            and payload.get("proposal_strategy_seed") is not None
            else None,
            tuple(string(item) for item in read_list(payload, "operator_families"))
            if schema == STATE_SCHEMA
            else (),
            read_float(payload, "best_score")
            if schema == STATE_SCHEMA
            else read_float(payload, "incumbent_score"),
            read_int(payload, "best_iteration") if schema == STATE_SCHEMA else 0,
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
    seed_keys = retry_keys | {"proposal_strategy_seed"}
    current_keys = seed_keys | {
        "operator_families",
        "best_score",
        "best_iteration",
    }
    schema = payload.get("schema")
    supported = {
        OLDEST_STATE_SCHEMA: base_keys,
        LEGACY_STATE_SCHEMA: retry_keys,
        EARLIER_STATE_SCHEMA: retry_keys,
        OLDER_STATE_SCHEMA: retry_keys,
        PREVIOUS_STATE_SCHEMA: seed_keys,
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
