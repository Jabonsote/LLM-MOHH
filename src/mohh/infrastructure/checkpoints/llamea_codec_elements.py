"""Decode LLaMEA checkpoint feedback and proposal-failure elements."""

from collections.abc import Mapping
from typing import Literal, cast

from mohh.infrastructure.checkpoints.values import (
    finite_float,
    read_bool,
    read_int,
    read_string,
    string,
)
from mohh.search.llamea.feedback import FeedbackArtifact
from mohh.search.llamea.state import ProposalGenerationFailure


def _read_feedback(payload: object) -> FeedbackArtifact:
    if not isinstance(payload, Mapping):
        raise ValueError("LLaMEA checkpoint feedback is invalid")
    values = payload.get("values")
    if not isinstance(values, Mapping):
        raise ValueError("LLaMEA checkpoint feedback values are invalid")
    legacy_keys = {"policy", "context_id", "values", "reason"}
    optional_keys = {
        "repair_stage",
        "repair_cause_type",
        "incumbent_change",
        "rejected_decisions",
        "competitive_change",
    }
    allowed_keys = legacy_keys | optional_keys
    if not set(payload).issubset(allowed_keys) or any(
        not isinstance(key, str) for key in values
    ):
        raise ValueError("LLaMEA checkpoint feedback structure is invalid")
    policy = payload.get("policy")
    if policy not in ("disabled", "ranking"):
        raise ValueError("LLaMEA checkpoint feedback policy is invalid")
    rejected = payload.get("rejected_decisions", ())
    if not isinstance(rejected, list) or any(
        not isinstance(item, str) for item in rejected
    ):
        raise ValueError("LLaMEA checkpoint rejected decisions are invalid")
    return FeedbackArtifact(
        cast(Literal["disabled", "ranking"], policy),
        payload.get("context_id"),
        {key: finite_float(value) for key, value in values.items()},
        payload.get("reason"),
        payload.get("repair_stage"),
        payload.get("repair_cause_type"),
        incumbent_change=str(payload.get("incumbent_change", "")),
        rejected_decisions=tuple(rejected),
        competitive_change=str(payload.get("competitive_change", "")),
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
    if stage not in ("validation", "parsing", "provider", "evaluation"):
        raise ValueError("LLaMEA checkpoint proposal failure stage is invalid")
    return ProposalGenerationFailure(
        read_int(payload, "iteration"),
        read_int(payload, "retry"),
        cast(Literal["validation", "parsing", "provider", "evaluation"], stage),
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
