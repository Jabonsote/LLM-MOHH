"""Immutable, content-addressed plans for initial decision populations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray

from mohh.evaluation._initial_population_hashing import cohort_hash, plan_hash
from mohh.evaluation._initial_population_validation import (
    decode_cohort_fields,
    immutable_decisions,
    nonnegative_int,
    payload_value,
    required_text,
    validate_optional_hash,
    validate_plan_payload,
    validate_sha256,
)

SCHEMA_VERSION = 1


@dataclass(frozen=True, eq=False)
class InitialPopulationCohort:
    """Decision matrix and source-instance identity for one planned cohort."""

    instance_id: str
    instance_sha256: str
    decisions: NDArray[np.generic]
    content_sha256: str = ""

    def __post_init__(self) -> None:
        required_text(self.instance_id, "instance_id")
        validate_sha256(self.instance_sha256, "instance_sha256")
        decisions = immutable_decisions(self.decisions)
        digest = cohort_hash(self.instance_id, self.instance_sha256, decisions)
        validate_optional_hash(self.content_sha256, digest, "cohort")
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
        required_text(self.split, "split")
        for name in ("design_id", "sampler_id", "sampling_config_id"):
            required_text(getattr(self, name), name)
        nonnegative_int(self.repetition, "repetition")
        nonnegative_int(self.seed, "seed")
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
        digest = plan_hash(self._identity_payload(frozen))
        validate_optional_hash(self.plan_id, digest, "plan")
        object.__setattr__(self, "cohorts", frozen)
        object.__setattr__(self, "plan_id", digest)

    def to_payload(self) -> dict[str, object]:
        """Return a JSON-compatible payload including its content identity."""
        payload = self._identity_payload(self.cohorts)
        return {**payload, "plan_id": self.plan_id}

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> InitialPopulationPlan:
        """Restore a plan while rejecting unknown, missing, or altered fields."""
        raw_cohorts = validate_plan_payload(payload, SCHEMA_VERSION)
        cohorts = {
            key: _cohort_from_payload(key, value)
            for key, value in raw_cohorts.items()
            if isinstance(key, str)
        }
        if len(cohorts) != len(raw_cohorts):
            raise ValueError("initial population plan instance identity is invalid")
        return cls(
            split=payload_value(payload, "split", str),
            repetition=payload_value(payload, "repetition", int),
            design_id=payload_value(payload, "design_id", str),
            sampler_id=payload_value(payload, "sampler_id", str),
            sampling_config_id=payload_value(payload, "sampling_config_id", str),
            seed=payload_value(payload, "seed", int),
            cohorts=cohorts,
            plan_id=payload_value(payload, "plan_id", str),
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
    instance_sha256, decisions, content_sha256 = decode_cohort_fields(raw)
    return InitialPopulationCohort(
        instance_id=instance_id,
        instance_sha256=instance_sha256,
        decisions=decisions,
        content_sha256=content_sha256,
    )


def _cohort_payload(cohort: InitialPopulationCohort) -> dict[str, object]:
    return {
        "instance_sha256": cohort.instance_sha256,
        "decisions": cohort.decisions.tolist(),
        "dtype": cohort.decisions.dtype.str,
        "shape": list(cohort.decisions.shape),
        "content_sha256": cohort.content_sha256,
    }
