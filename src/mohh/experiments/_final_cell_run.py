"""Execute one final-evaluation cell and build its observation template."""

from __future__ import annotations

from time import perf_counter_ns

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.experiments._final_cell_tasks import _CellOutcome, _CellTask
from mohh.experiments.final_run_observation import observation_template
from mohh.experiments.final_run_sampling import (
    fixed_population_sampling,
    make_mutation,
)
from mohh.moea.contracts import Moea


def _adapter(task: _CellTask) -> Moea:
    """MOEA adapter of the cell, built from its evaluator and registry."""
    definition = task.evaluator.definition
    return task.registry.build(
        definition.evaluator_moea_id,
        task.evaluator.algorithm,
        PermutationCrossover(task.operator, prob=definition.crossover_probability),
        make_mutation(definition),
        fixed_population_sampling(task.sample),
    )


def run_cell(task: _CellTask) -> _CellOutcome:
    """Execute one independent cell; every input determines its result."""
    adapter = _adapter(task)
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


__all__ = ["run_cell"]


__all__ = ["run_cell"]
