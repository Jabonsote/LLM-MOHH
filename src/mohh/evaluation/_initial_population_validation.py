"""Validation helpers for immutable initial population plans."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray


def immutable_decisions(value: NDArray[np.generic]) -> NDArray[np.generic]:
    """Return a frozen, validated numeric decision matrix."""
    decisions = np.ascontiguousarray(value)
    if decisions.ndim != 2 or min(decisions.shape, default=0) < 1:
        raise ValueError("initial decisions must be a nonempty matrix")
    if decisions.dtype.kind not in {"i", "u", "f"}:
        raise ValueError("initial decisions must have a numeric dtype")
    if not np.isfinite(decisions).all():
        raise ValueError("initial decisions must be finite")
    frozen = np.frombuffer(decisions.tobytes(order="C"), dtype=decisions.dtype)
    frozen = frozen.reshape(decisions.shape)
    frozen.setflags(write=False)
    return frozen


def required_text(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def nonnegative_int(value: object, name: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def validate_sha256(value: str, name: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(char not in "0123456789abcdef" for char in value)
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")


def validate_optional_hash(value: str, expected: str, name: str) -> None:
    if value and value != expected:
        raise ValueError(f"initial population {name} identity does not match")


def payload_value(payload: Mapping[str, Any], key: str, expected: type) -> Any:
    """Read a payload field after checking its exact type."""
    value = payload[key]
    if expected is int and type(value) is not int:
        raise ValueError(f"initial population {key} has an invalid type")
    if expected is str and not isinstance(value, str):
        raise ValueError(f"initial population {key} has an invalid type")
    return value


PLAN_PAYLOAD_FIELDS = {
    "schema_version",
    "split",
    "repetition",
    "design_id",
    "sampler_id",
    "sampling_config_id",
    "seed",
    "cohorts",
    "plan_id",
}


def validate_plan_payload(
    payload: Mapping[str, object], schema_version: int
) -> Mapping[str, object]:
    """Validate plan field names and schema version, returning the cohorts."""
    if not isinstance(payload, Mapping) or set(payload) != PLAN_PAYLOAD_FIELDS:
        raise ValueError("initial population plan payload fields are invalid")
    if type(payload["schema_version"]) is not int or (
        payload["schema_version"] != schema_version
    ):
        raise ValueError("initial population plan schema version is unsupported")
    raw_cohorts = payload["cohorts"]
    if not isinstance(raw_cohorts, Mapping) or not raw_cohorts:
        raise ValueError("initial population plan cohorts are invalid")
    return raw_cohorts


def decode_cohort_fields(raw: object) -> tuple[str, NDArray[np.generic], str]:
    """Validate and decode a cohort payload into its constructor fields."""
    expected = {"instance_sha256", "decisions", "dtype", "shape", "content_sha256"}
    if not isinstance(raw, Mapping) or set(raw) != expected:
        raise ValueError("initial population cohort payload fields are invalid")
    dtype, shape, values = raw["dtype"], raw["shape"], raw["decisions"]
    if not isinstance(dtype, str) or not isinstance(shape, list):
        raise ValueError("initial population cohort metadata is invalid")
    if any(type(size) is not int or size < 1 for size in shape):
        raise ValueError("initial population cohort shape is invalid")
    try:
        requested_dtype = np.dtype(dtype)
        source = np.asarray(values)
        array = np.asarray(values, dtype=requested_dtype)
    except (TypeError, ValueError) as error:
        raise ValueError("initial population decisions are invalid") from error
    if array.shape != tuple(shape):
        raise ValueError("initial population decision shape does not match")
    if source.dtype.kind not in {"i", "u", "f"} or not np.array_equal(source, array):
        raise ValueError("initial population decisions lose information in decoding")
    return (
        payload_value(raw, "instance_sha256", str),
        array,
        payload_value(raw, "content_sha256", str),
    )
