"""Execute the declared candidate/evaluator matrix and record raw evidence."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np
from numpy.typing import NDArray

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.core.parallel import parallel_map, resolve_workers
from mohh.evaluation.final import FinalObservation
from mohh.experiments._final_cell_evidence import (
    FinalCellKey,
    final_cell_key,
    missing_checkpoint_record,
    resolve_attempt_number,
)
from mohh.experiments.final_checkpoints import checkpoint_batch_from_results
from mohh.experiments.final_run_config import (
    FinalRunCandidate,
    FinalRunConfig,
    FinalRunRepetition,
)
from mohh.experiments.final_run_execution_persistence import record_moea_execution
from mohh.experiments.final_run_observation import observation_template
from mohh.experiments.final_run_sampling import (
    InitialPopulationCache,
    fixed_population_sampling,
    initial_population,
    make_mutation,
)
from mohh.experiments.final_run_setup import ResolvedFinalDesign
from mohh.experiments.final_run_setup_contracts import ResolvedFinalEvaluator
from mohh.experiments.store import ExperimentRun
from mohh.moea.composition import default_moea_registry
from mohh.moea.contracts import MoeaResult
from mohh.moea.registry import MoeaRegistry
from mohh.operators.permutation import PairOperator
from mohh.problems.contracts import Problem

__all__ = ["FinalCellKey", "FinalCellBatch", "evaluate_final_cells", "final_cell_key"]


@dataclass(frozen=True)
class FinalCellBatch:
    """Available observations and explicit missing-budget evidence."""

    observations: tuple[FinalObservation, ...]
    missing_checkpoints: tuple[dict[str, object], ...]


@dataclass(frozen=True)
class _CellTask:
    candidate: FinalRunCandidate
    operator: PairOperator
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


@dataclass(frozen=True)
class _CellOutcome:
    task: _CellTask
    result: MoeaResult
    template: FinalObservation
    elapsed: int


def _run_cell(task: _CellTask) -> _CellOutcome:
    """Execute one independent cell; every input determines its result."""
    definition = task.evaluator.definition
    adapter = default_moea_registry().build(
        definition.evaluator_moea_id,
        task.evaluator.algorithm,
        PermutationCrossover(task.operator, prob=definition.crossover_probability),
        make_mutation(definition),
        fixed_population_sampling(task.sample),
    )
    started = perf_counter_ns()
    result = adapter.run(task.problem, task.repetition.seed)
    elapsed = perf_counter_ns() - started
    template = observation_template(
        task.candidate,
        task.evaluator,
        task.instance_id,
        task.digest,
        task.dataset_split,
        task.budget_id,
        task.sampling_configuration_id,
        task.paired_initial_population,
        task.repetition,
        result,
        elapsed,
        task.group_id,
        task.sampling_seed,
    )
    return _CellOutcome(task, result, template, elapsed)


def evaluate_final_cells(
    config: FinalRunConfig,
    design: ResolvedFinalDesign,
    candidates: tuple[tuple[FinalRunCandidate, PairOperator], ...],
    registry: MoeaRegistry,
    run: ExperimentRun,
    *,
    completed_cell_keys: frozenset[FinalCellKey] = frozenset(),
    completed_observations: tuple[FinalObservation, ...] = (),
    next_attempt_numbers: Mapping[FinalCellKey, int] | None = None,
) -> FinalCellBatch:
    """Execute pending cells and preserve each requested checkpoint status."""
    cache: InitialPopulationCache = {}
    observations: list[FinalObservation] = list(completed_observations)
    missing_checkpoints: list[dict[str, object]] = []
    budget_ids = {item.evaluations: item.budget_id for item in config.budgets}
    pending = []
    for candidate, operator in candidates:
        for evaluator in design.evaluators:
            for instance_id, (problem, digest) in design.instances.items():
                for repetition in config.repetitions:
                    cell_key = final_cell_key(
                        candidate, evaluator, instance_id, repetition
                    )
                    if cell_key in completed_cell_keys:
                        continue
                    attempt_number = resolve_attempt_number(
                        cell_key, next_attempt_numbers
                    )
                    sample, group_id, sampling_seed = initial_population(
                        config,
                        cache,
                        evaluator.definition,
                        evaluator.algorithm,
                        evaluator.configuration_id,
                        instance_id,
                        problem,
                        repetition.repetition,
                        repetition.seed,
                    )
                    pending.append(
                        _CellTask(
                            candidate,
                            operator,
                            evaluator,
                            instance_id,
                            problem,
                            digest,
                            repetition,
                            attempt_number,
                            sample,
                            group_id,
                            sampling_seed,
                            config.dataset_split,
                            config.budgets[0].budget_id,
                            config.sampling_configuration_id,
                            config.paired_initial_population,
                        )
                    )
    outcomes = parallel_map(
        _run_cell,
        pending,
        workers=resolve_workers(config.workers),
        threads=True,
    )
    for outcome in outcomes:
        record_moea_execution(
            run,
            outcome.template,
            outcome.elapsed,
            outcome.result.checkpoints,
            attempt_number=outcome.task.attempt_number,
        )
        batch = checkpoint_batch_from_results(
            outcome.template, budget_ids, outcome.result.checkpoints
        )
        observations.extend(batch.observations)
        missing_checkpoints.extend(
            missing_checkpoint_record(
                outcome.task.candidate,
                outcome.task.evaluator,
                outcome.task.instance_id,
                outcome.task.repetition,
                item.budget_id,
                item.requested_evaluations,
            )
            for item in batch.missing
        )
    return FinalCellBatch(tuple(observations), tuple(missing_checkpoints))
