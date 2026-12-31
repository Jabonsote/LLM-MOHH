"""Task dataclasses and one-cell construction for final cell execution."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from mohh.evaluation.final import FinalObservation
from mohh.experiments._final_cell_evidence import (
    FinalCellKey,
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
from mohh.experiments.final_run_setup_contracts import (
    ResolvedFinalDesign,
    ResolvedFinalEvaluator,
)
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
class _CellPlan:
    """Everything one pending cell needs, besides the shared run context."""

    config: FinalRunConfig
    cache: InitialPopulationCache
    registry: MoeaRegistry | None
    completed_cell_keys: frozenset[FinalCellKey]
    next_attempt_numbers: Mapping[FinalCellKey, int] | None
    progress_path: str | None = None


@dataclass(frozen=True)
class _PendingCell:
    """Cheap cell descriptor; population sampling is deliberately deferred."""

    candidate: FinalRunCandidate
    operator: PairOperator | None
    evaluator: ResolvedFinalEvaluator
    instance_id: str
    problem: Problem
    digest: str
    operator_spec: FinalOperatorSpec | None


def pending_cells(
    design: ResolvedFinalDesign,
    candidates: tuple[tuple[FinalRunCandidate, PairOperator], ...],
    operator_specs: tuple[FinalOperatorSpec | None, ...],
) -> Iterator[_PendingCell]:
    """Yield descriptors without sampling populations or building groups."""
    specs = {
        candidate.candidate_id: spec
        for (candidate, _), spec in zip(candidates, operator_specs, strict=True)
    }
    for candidate, operator in candidates:
        spec = specs[candidate.candidate_id]
        for evaluator in design.evaluators:
            for instance_id, (problem, digest) in design.instances.items():
                if not evaluator.definition.applies_to(instance_id):
                    continue
                yield _PendingCell(
                    candidate,
                    None if spec is not None else operator,
                    evaluator,
                    instance_id,
                    problem,
                    digest,
                    spec,
                )


def build_task(
    plan: _CellPlan,
    cell: _PendingCell,
    repetition: FinalRunRepetition,
    key: FinalCellKey,
) -> _CellTask:
    """Sample only after the scheduler has claimed this execution."""
    evaluator = cell.evaluator
    sample, group_id, sampling_seed = initial_population(
        plan.config,
        plan.cache,
        evaluator.definition,
        evaluator.algorithm,
        evaluator.configuration_id,
        cell.instance_id,
        cell.problem,
        repetition.repetition,
        repetition.seed,
    )
    return _CellTask(
        cell.candidate,
        cell.operator,
        evaluator,
        cell.instance_id,
        cell.problem,
        cell.digest,
        repetition,
        resolve_attempt_number(key, plan.next_attempt_numbers),
        sample,
        group_id,
        sampling_seed,
        plan.config.dataset_split,
        plan.config.budgets[0].budget_id,
        plan.config.sampling_configuration_id,
        plan.config.paired_initial_population,
        plan.registry,
        plan.progress_path,
        cell.operator_spec,
    )
