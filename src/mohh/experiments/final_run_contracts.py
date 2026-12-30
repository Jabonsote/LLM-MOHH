"""Immutable data contracts for configured final evaluation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TypeAlias

JsonScalar: TypeAlias = str | int | float | bool | None
FrozenJson: TypeAlias = (
    JsonScalar | tuple["FrozenJson", ...] | Mapping[str, "FrozenJson"]
)


@dataclass(frozen=True)
class FinalRunCandidate:
    candidate_id: str
    method: str
    operator_id: str
    operator_artifact_id: str
    generator_moea_id: str | None = None
    generator_model_id: str | None = None
    representative: str | None = None


@dataclass(frozen=True)
class FinalRunEvaluator:
    evaluator_moea_id: str
    parameters: Mapping[str, FrozenJson]
    mutation_id: str
    mutation_probability: float
    crossover_probability: float
    excluded_instance_ids: tuple[str, ...] = ()

    def applies_to(self, instance_id: str) -> bool:
        return instance_id not in self.excluded_instance_ids


@dataclass(frozen=True)
class FinalRunRepetition:
    repetition: int
    seed: int


@dataclass(frozen=True)
class FinalRunBudget:
    budget_id: str
    evaluations: int


@dataclass(frozen=True)
class FinalRunConfig:
    dataset_root: str
    manifest_path: str
    dataset_split: str
    instance_ids: tuple[str, ...]
    candidates: tuple[FinalRunCandidate, ...]
    evaluators: tuple[FinalRunEvaluator, ...]
    repetitions: tuple[FinalRunRepetition, ...]
    budgets: tuple[FinalRunBudget, ...]
    sampling_configuration_id: str
    paired_initial_population: bool
    provenance: Mapping[str, FrozenJson]
    workers: int = 0
