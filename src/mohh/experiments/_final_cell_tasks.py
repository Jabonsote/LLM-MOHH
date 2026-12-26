"""Task dataclasses and one-cell construction for final cell execution."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from mohh.evaluation.final import FinalObservation
from mohh.experiments._final_cell_evidence import (
    FinalCellKey,
    final_cell_key,
    resolve_attempt_number,
)
from mohh.experiments.final_operator_resolver import FinalOperatorSpec
from mohh.experiments.final_run_config import (
    FinalRunCandidate,
    FinalRunConfig,
    FinalRunRepetition,
)
from mohh.experiments.final_run_sampling import (
    InitialPopulationCache,
    initial_population,
)
from mohh.experiments.final_run_setup_contracts import ResolvedFinalEvaluator
from mohh.moea.contracts import MoeaResult
from mohh.moea.registry import MoeaRegistry
from mohh.operators.permutation import PairOperator
from mohh.problems.contracts import Problem


@dataclass(frozen=True)
class _CellTask:
    candidate: FinalRunCandidate
    operator: PairOperator | None
    evaluator: ResolvedFinalEvaluator
    instance_id: str
    problem: Problem
    digest: str
    repetition: FinalRunRepetition
    attempt_number: int
    sample: NDArray[np.int64]
    group_id: str
    sampling_seed: int
    dataset_split: str
    budget_id: str
    sampling_configuration_id: str
    paired_initial_population: bool
    registry: MoeaRegistry | None
    progress_path: str | None
    operator_spec: FinalOperatorSpec | None = None


@dataclass(frozen=True)
class _CellOutcome:
    result: MoeaResult
    template: FinalObservation
    elapsed: int


@dataclass(frozen=True)
class _CellRepetition:
    repetition: FinalRunRepetition
    attempt_number: int
    sample: NDArray[np.int64]
    group_id: str
    sampling_seed: int


@dataclass(frozen=True)
class _CellGroup:
    """One candidate/evaluator/instance with all independent repetitions."""

    candidate: FinalRunCandidate
    operator: PairOperator | None
    evaluator: ResolvedFinalEvaluator
    instance_id: str
    problem: Problem
    digest: str
    repetitions: tuple[_CellRepetition, ...]
    dataset_split: str
    budget_id: str
    sampling_configuration_id: str
    paired_initial_population: bool
    registry: MoeaRegistry | None
    progress_path: str | None
    operator_spec: FinalOperatorSpec | None = None

    def task(self, item: _CellRepetition) -> _CellTask:
        return _CellTask(
            self.candidate,
            self.operator,
            self.evaluator,
            self.instance_id,
            self.problem,
            self.digest,
            item.repetition,
            item.attempt_number,
            item.sample,
            item.group_id,
            item.sampling_seed,
            self.dataset_split,
            self.budget_id,
            self.sampling_configuration_id,
            self.paired_initial_population,
            self.registry,
            self.progress_path,
            self.operator_spec,
        )

    def tasks(self) -> tuple[_CellTask, ...]:
        return tuple(self.task(item) for item in self.repetitions)


@dataclass(frozen=True)
class _CellPlan:
    """Everything one pending cell needs, besides the shared run context."""

    config: FinalRunConfig
    cache: InitialPopulationCache
    registry: MoeaRegistry | None
    completed_cell_keys: frozenset[FinalCellKey]
    next_attempt_numbers: Mapping[FinalCellKey, int] | None
    progress_path: str | None = None


def _sampling(
    plan: _CellPlan,
    evaluator: ResolvedFinalEvaluator,
    instance_id: str,
    problem: Problem,
    repetition: FinalRunRepetition,
) -> tuple[NDArray[np.int64], str, int]:
    """Initial population of one cell with its group and sampling seed."""
    return initial_population(
        plan.config,
        plan.cache,
        evaluator.definition,
        evaluator.algorithm,
        evaluator.configuration_id,
        instance_id,
        problem,
        repetition.repetition,
        repetition.seed,
    )


def build_task(
    plan: _CellPlan,
    candidate: FinalRunCandidate,
    operator: PairOperator | None,
    evaluator: ResolvedFinalEvaluator,
    instance_id: str,
    problem: Problem,
    digest: str,
    repetition: FinalRunRepetition,
    operator_spec: FinalOperatorSpec | None = None,
) -> _CellTask | None:
    """Task of one pending cell, or None when the cell is already completed."""
    cell_key = final_cell_key(candidate, evaluator, instance_id, repetition)
    if cell_key in plan.completed_cell_keys:
        return None
    sample, group_id, sampling_seed = _sampling(
        plan, evaluator, instance_id, problem, repetition
    )
    return _CellTask(
        candidate,
        operator,
        evaluator,
        instance_id,
        problem,
        digest,
        repetition,
        resolve_attempt_number(cell_key, plan.next_attempt_numbers),
        sample,
        group_id,
        sampling_seed,
        plan.config.dataset_split,
        plan.config.budgets[0].budget_id,
        plan.config.sampling_configuration_id,
        plan.config.paired_initial_population,
        plan.registry,
        plan.progress_path,
        operator_spec,
    )


def build_group(
    plan: _CellPlan,
    candidate: FinalRunCandidate,
    operator: PairOperator | None,
    evaluator: ResolvedFinalEvaluator,
    instance_id: str,
    problem: Problem,
    digest: str,
    operator_spec: FinalOperatorSpec | None = None,
) -> _CellGroup | None:
    """Build one transport unit for all pending repetitions of a cell family."""
    repetitions: list[_CellRepetition] = []
    for repetition in plan.config.repetitions:
        cell_key = final_cell_key(candidate, evaluator, instance_id, repetition)
        if cell_key in plan.completed_cell_keys:
            continue
        sample, group_id, sampling_seed = _sampling(
            plan, evaluator, instance_id, problem, repetition
        )
        repetitions.append(
            _CellRepetition(
                repetition,
                resolve_attempt_number(cell_key, plan.next_attempt_numbers),
                sample,
                group_id,
                sampling_seed,
            )
        )
    if not repetitions:
        return None
    return _CellGroup(
        candidate,
        operator,
        evaluator,
        instance_id,
        problem,
        digest,
        tuple(repetitions),
        plan.config.dataset_split,
        plan.config.budgets[0].budget_id,
        plan.config.sampling_configuration_id,
        plan.config.paired_initial_population,
        plan.registry,
        plan.progress_path,
        operator_spec,
    )
