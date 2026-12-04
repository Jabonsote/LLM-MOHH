"""Immutable result models shared by ranking implementations."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import numpy as np
from numpy.typing import NDArray

from mohh.evaluation.contracts import EvaluationContext
from mohh.identity import config_id


@dataclass(frozen=True)
class RankingSnapshot:
    """Complete ranking state for one cohort and scientific context."""

    candidate_ids: tuple[str, ...]
    consolidated_front: NDArray[np.float64]
    nadir: NDArray[np.float64]
    hypervolumes: Mapping[str, float]
    ranks: Mapping[str, float]
    fitness: Mapping[str, float]
    protocol_version: str = "search-hv-1"
    instance_ranks: Mapping[str, Mapping[str, float]] = MappingProxyType({})
    evaluation_context: EvaluationContext | None = None
    instance_hypervolumes: Mapping[str, Mapping[str, float]] = MappingProxyType({})
    instance_nadirs: Mapping[str, NDArray[np.float64]] = MappingProxyType({})

    @property
    def snapshot_id(self) -> str:
        """Content identity for this cohort, context, and published metrics."""
        context = self.evaluation_context
        context_payload = (
            None
            if context is None
            else {
                "context_id": context.context_id,
                "instance_ids": list(context.instance_ids),
                "moea_id": context.moea_id,
                "seed": context.seed,
                "budget_id": context.budget_id,
            }
        )
        payload = {
            "protocol_version": self.protocol_version,
            "candidate_ids": list(self.candidate_ids),
            "context": context_payload,
            "consolidated_front": self.consolidated_front.tolist(),
            "nadir": self.nadir.tolist(),
            "hypervolumes": dict(self.hypervolumes),
            "fitness": dict(self.fitness),
            "ranks": dict(self.ranks),
            "instance_ranks": {
                key: dict(value) for key, value in self.instance_ranks.items()
            },
            "instance_hypervolumes": {
                key: dict(value) for key, value in self.instance_hypervolumes.items()
            },
            "instance_nadirs": {
                key: value.tolist() for key, value in self.instance_nadirs.items()
            },
        }
        return "ranking-snapshot-v1:" + config_id(payload)

    def __post_init__(self) -> None:
        validate_candidate_ids(self.candidate_ids)
        candidate_ids = set(self.candidate_ids)
        for name, values in (
            ("hypervolumes", self.hypervolumes),
            ("ranks", self.ranks),
            ("fitness", self.fitness),
        ):
            if values and set(values) != candidate_ids:
                raise ValueError(f"snapshot {name} keys must match candidates")
        object.__setattr__(
            self, "consolidated_front", readonly(self.consolidated_front)
        )
        object.__setattr__(self, "nadir", readonly(self.nadir))
        object.__setattr__(
            self, "hypervolumes", MappingProxyType(dict(self.hypervolumes))
        )
        object.__setattr__(self, "ranks", MappingProxyType(dict(self.ranks)))
        object.__setattr__(self, "fitness", MappingProxyType(dict(self.fitness)))
        object.__setattr__(self, "instance_ranks", freeze_nested(self.instance_ranks))
        object.__setattr__(
            self, "instance_hypervolumes", freeze_nested(self.instance_hypervolumes)
        )
        object.__setattr__(
            self,
            "instance_nadirs",
            MappingProxyType(
                {key: readonly(value) for key, value in self.instance_nadirs.items()}
            ),
        )


def validate_candidate_ids(candidate_ids: tuple[str, ...]) -> None:
    if not isinstance(candidate_ids, tuple) or not candidate_ids:
        raise ValueError("snapshot candidate IDs must be a nonempty tuple")
    if any(
        not isinstance(candidate, str) or not candidate.strip()
        for candidate in candidate_ids
    ):
        raise ValueError("snapshot candidate identities must be nonempty strings")
    if len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError("snapshot candidate IDs must be unique")


def readonly(values: NDArray[np.float64]) -> NDArray[np.float64]:
    result = np.array(values, dtype=np.float64, copy=True)
    result.setflags(write=False)
    return result


def freeze_nested(
    values: Mapping[str, Mapping[str, float]],
) -> Mapping[str, Mapping[str, float]]:
    return MappingProxyType(
        {key: MappingProxyType(dict(value)) for key, value in values.items()}
    )
