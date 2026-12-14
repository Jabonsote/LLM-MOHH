"""Immutable result models shared by ranking implementations."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Mapping

import numpy as np
from numpy.typing import NDArray

from mohh.core.identity import config_id

if TYPE_CHECKING:
    from mohh.evaluation.contracts import EvaluationContext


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
    instance_archive_ids: Mapping[str, str] = MappingProxyType({})
    indicator: str = "hypervolume"
    indicator_values: Mapping[str, float] = MappingProxyType({})
    instance_indicator_values: Mapping[str, Mapping[str, float]] = MappingProxyType(
        {}
    )

    @property
    def snapshot_id(self) -> str:
        """Content identity for this cohort, context, and published metrics."""
        return "ranking-snapshot-v1:" + config_id(_snapshot_payload(self))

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
        if not isinstance(self.indicator, str) or not self.indicator.strip():
            raise ValueError("snapshot indicator must be a nonempty string")
        if self.indicator_values and set(self.indicator_values) != candidate_ids:
            raise ValueError("snapshot indicator values must match candidates")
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
            "instance_indicator_values",
            freeze_nested(
                self.instance_indicator_values or self.instance_hypervolumes
            ),
        )
        object.__setattr__(
            self,
            "instance_nadirs",
            MappingProxyType(
                {key: readonly(value) for key, value in self.instance_nadirs.items()}
            ),
        )
        object.__setattr__(
            self,
            "instance_archive_ids",
            MappingProxyType(dict(self.instance_archive_ids)),
        )
        object.__setattr__(
            self,
            "indicator_values",
            MappingProxyType(dict(self.indicator_values)),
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


def _snapshot_payload(snapshot: RankingSnapshot) -> dict[str, object]:
    context = snapshot.evaluation_context
    return {
        "protocol_version": snapshot.protocol_version,
        "candidate_ids": list(snapshot.candidate_ids),
        "context": _context_payload(context),
        "consolidated_front": snapshot.consolidated_front.tolist(),
        "nadir": snapshot.nadir.tolist(),
        "hypervolumes": dict(snapshot.hypervolumes),
        "fitness": dict(snapshot.fitness),
        "ranks": dict(snapshot.ranks),
        "instance_ranks": {
            key: dict(value) for key, value in snapshot.instance_ranks.items()
        },
        "instance_hypervolumes": {
            key: dict(value) for key, value in snapshot.instance_hypervolumes.items()
        },
        "instance_nadirs": {
            key: value.tolist() for key, value in snapshot.instance_nadirs.items()
        },
        "instance_archive_ids": dict(snapshot.instance_archive_ids),
        "indicator": snapshot.indicator,
        "indicator_values": dict(snapshot.indicator_values),
        "instance_indicator_values": {
            key: dict(value)
            for key, value in snapshot.instance_indicator_values.items()
        },
    }


def _context_payload(context: EvaluationContext | None) -> dict[str, object] | None:
    if context is None:
        return None
    return {
        "context_id": context.context_id,
        "instance_ids": list(context.instance_ids),
        "moea_id": context.moea_id,
        "seed": context.seed,
        "budget_id": context.budget_id,
    }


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
