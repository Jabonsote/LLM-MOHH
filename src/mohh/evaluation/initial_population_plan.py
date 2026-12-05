"""Immutable, content-addressed plans for initial decision populations."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

SCHEMA_VERSION = 1


@dataclass(frozen=True, eq=False)
class InitialPopulationCohort:
    """Decision matrix and source-instance identity for one planned cohort."""

    instance_id: str
    instance_sha256: str
    decisions: NDArray[np.generic]
    content_sha256: str = ""

    def __post_init__(self) -> None:
        _required_text(self.instance_id, "instance_id")
        _validate_sha256(self.instance_sha256, "instance_sha256")
        decisions = _immutable_decisions(self.decisions)
        digest = _cohort_hash(self.instance_id, self.instance_sha256, decisions)
        _validate_optional_hash(self.content_sha256, digest, "cohort")
        object.__setattr__(self, "decisions", decisions)
        object.__setattr__(self, "content_sha256", digest)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, InitialPopulationCohort) and (
            self.content_sha256 == other.content_sha256
            and np.array_equal(self.decisions, other.decisions)
        )


@dataclass(frozen=True)
class InitialPopulationPlan:
    """Immutable initial decisions for a single split and repetition."""

    split: str
    repetition: int
    design_id: str
    sampler_id: str
    sampling_config_id: str
    seed: int
    cohorts: Mapping[str, InitialPopulationCohort]
    plan_id: str = ""

    def __post_init__(self) -> None:
        _required_text(self.split, "split")
        for name in ("design_id", "sampler_id", "sampling_config_id"):
            _required_text(getattr(self, name), name)
        _nonnegative_int(self.repetition, "repetition")
        _nonnegative_int(self.seed, "seed")
        if not isinstance(self.cohorts, Mapping) or not self.cohorts:
            raise ValueError("cohorts must be a nonempty mapping")
        cohorts = dict(self.cohorts)
        if any(
            not isinstance(key, str)
            or not isinstance(value, InitialPopulationCohort)
            or key != value.instance_id
            for key, value in cohorts.items()
        ):
            raise ValueError("cohort keys must match their instance identities")
        frozen = MappingProxyType(dict(sorted(cohorts.items())))
        digest = _plan_hash(self._identity_payload(frozen))
        _validate_optional_hash(self.plan_id, digest, "plan")
        object.__setattr__(self, "cohorts", frozen)
        object.__setattr__(self, "plan_id", digest)

    def to_payload(self) -> dict[str, object]:
        """Return a JSON-compatible payload including its content identity."""
        payload = self._identity_payload(self.cohorts)
        return {**payload, "plan_id": self.plan_id}

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> InitialPopulationPlan:
        """Restore a plan while rejecting unknown, missing, or altered fields."""
        expected = {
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
        if not isinstance(payload, Mapping) or set(payload) != expected:
            raise ValueError("initial population plan payload fields are invalid")
        if type(payload["schema_version"]) is not int or (
            payload["schema_version"] != SCHEMA_VERSION
        ):
            raise ValueError("initial population plan schema version is unsupported")
        raw_cohorts = payload["cohorts"]
        if not isinstance(raw_cohorts, Mapping) or not raw_cohorts:
            raise ValueError("initial population plan cohorts are invalid")
        cohorts = {
            key: _cohort_from_payload(key, value)
            for key, value in raw_cohorts.items()
            if isinstance(key, str)
        }
        if len(cohorts) != len(raw_cohorts):
            raise ValueError("initial population plan instance identity is invalid")
        return cls(
            split=_payload_value(payload, "split", str),
            repetition=_payload_value(payload, "repetition", int),
            design_id=_payload_value(payload, "design_id", str),
            sampler_id=_payload_value(payload, "sampler_id", str),
            sampling_config_id=_payload_value(payload, "sampling_config_id", str),
            seed=_payload_value(payload, "seed", int),
            cohorts=cohorts,
            plan_id=_payload_value(payload, "plan_id", str),
        )

    def _identity_payload(
        self, cohorts: Mapping[str, InitialPopulationCohort]
    ) -> dict[str, object]:
        return {
            "schema_version": SCHEMA_VERSION,
            "split": self.split,
            "repetition": self.repetition,
            "design_id": self.design_id,
            "sampler_id": self.sampler_id,
            "sampling_config_id": self.sampling_config_id,
            "seed": self.seed,
            "cohorts": {key: _cohort_payload(value) for key, value in cohorts.items()},
        }


def _cohort_from_payload(instance_id: str, raw: object) -> InitialPopulationCohort:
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
    return InitialPopulationCohort(
        instance_id=instance_id,
        instance_sha256=_payload_value(raw, "instance_sha256", str),
        decisions=array,
        content_sha256=_payload_value(raw, "content_sha256", str),
    )


def _cohort_payload(cohort: InitialPopulationCohort) -> dict[str, object]:
    return {
        "instance_sha256": cohort.instance_sha256,
        "decisions": cohort.decisions.tolist(),
        "dtype": cohort.decisions.dtype.str,
        "shape": list(cohort.decisions.shape),
        "content_sha256": cohort.content_sha256,
    }


def _immutable_decisions(value: NDArray[np.generic]) -> NDArray[np.generic]:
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


def _cohort_hash(
    instance_id: str, instance_sha256: str, decisions: NDArray[np.generic]
) -> str:
    digest = hashlib.sha256()
    digest.update(
        _canonical_json(
            {
                "instance_id": instance_id,
                "instance_sha256": instance_sha256,
                "dtype": decisions.dtype.str,
                "shape": list(decisions.shape),
            }
        )
    )
    digest.update(decisions.tobytes(order="C"))
    return digest.hexdigest()


def _plan_hash(payload: Mapping[str, object]) -> str:
    return hashlib.sha256(_canonical_json(payload)).hexdigest()


def _canonical_json(payload: Mapping[str, object]) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _required_text(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _nonnegative_int(value: object, name: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _validate_sha256(value: str, name: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(char not in "0123456789abcdef" for char in value)
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")


def _validate_optional_hash(value: str, expected: str, name: str) -> None:
    if value and value != expected:
        raise ValueError(f"initial population {name} identity does not match")


def _payload_value(payload: Mapping[str, Any], key: str, expected: type) -> Any:
    value = payload[key]
    if expected is int and type(value) is not int:
        raise ValueError(f"initial population {key} has an invalid type")
    if expected is str and not isinstance(value, str):
        raise ValueError(f"initial population {key} has an invalid type")
    return value
