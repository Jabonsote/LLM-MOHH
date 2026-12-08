"""Codec helpers for initial population plan payloads."""

from collections.abc import Mapping
from typing import Any

from mohh.evaluation._initial_population_validation import (
    decode_cohort_fields,
    payload_value,
    validate_plan_payload,
)


def cohort_payload(cohort: Any) -> dict[str, object]:
    """Serialize one cohort without exposing numpy arrays directly."""
    return {
        "instance_sha256": cohort.instance_sha256,
        "decisions": cohort.decisions.tolist(),
        "dtype": cohort.decisions.dtype.str,
        "shape": list(cohort.decisions.shape),
        "content_sha256": cohort.content_sha256,
    }


def identity_payload(
    schema_version: int, fields: Mapping[str, object], cohorts: Mapping[str, Any]
) -> dict[str, object]:
    """Build the hash-bearing plan payload."""
    return {
        "schema_version": schema_version,
        **fields,
        "cohorts": {key: cohort_payload(value) for key, value in cohorts.items()},
    }


def plan_fields(payload: Mapping[str, object], schema_version: int) -> dict[str, Any]:
    """Decode scalar plan fields and per-instance cohort arguments."""
    raw_cohorts = validate_plan_payload(payload, schema_version)
    cohorts = {
        key: _cohort_args(key, value)
        for key, value in raw_cohorts.items()
        if isinstance(key, str)
    }
    if len(cohorts) != len(raw_cohorts):
        raise ValueError("initial population plan instance identity is invalid")
    return {
        "split": payload_value(payload, "split", str),
        "repetition": payload_value(payload, "repetition", int),
        "design_id": payload_value(payload, "design_id", str),
        "sampler_id": payload_value(payload, "sampler_id", str),
        "sampling_config_id": payload_value(payload, "sampling_config_id", str),
        "seed": payload_value(payload, "seed", int),
        "cohorts": cohorts,
        "plan_id": payload_value(payload, "plan_id", str),
    }


def _cohort_args(instance_id: str, raw: object) -> dict[str, object]:
    instance_sha256, decisions, content_sha256 = decode_cohort_fields(raw)
    return {
        "instance_id": instance_id,
        "instance_sha256": instance_sha256,
        "decisions": decisions,
        "content_sha256": content_sha256,
    }
