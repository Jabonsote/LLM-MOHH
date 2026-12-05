"""Integration coverage for one-run, multi-budget final observations."""

import numpy as np
import pytest
from pymoo.core.mutation import Mutation  # type: ignore[import-untyped]

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.adapters.pymoo_problem import PymooMQAP
from mohh.evaluation.final import FinalObservation
from mohh.experiments.final_checkpoints import observations_from_checkpoints
from mohh.moea import MoeadAdapter, MoeadConfig
from mohh.operators.permutation import permutation_pair
from mohh.problems.mqap import MQAP


class NoMutation(Mutation):  # type: ignore[misc]
    def _do(self, problem, values, **kwargs):  # type: ignore[no-untyped-def]
        return values


def test_one_moea_run_produces_paired_final_budget_observations(monkeypatch):
    import mohh.moea.moead as moead_module

    original_minimize = moead_module.minimize
    run_count = 0

    def count_minimize(*args, **kwargs):
        nonlocal run_count
        run_count += 1
        return original_minimize(*args, **kwargs)

    monkeypatch.setattr(moead_module, "minimize", count_minimize)
    problem = MQAP(
        np.asarray([[0, 1], [1, 0]]),
        np.asarray([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    result = MoeadAdapter(
        PermutationCrossover(permutation_pair("cx")), NoMutation()
    ).run(
        PymooMQAP(problem),
        MoeadConfig(
            partitions=1,
            neighbors=2,
            generations=2,
            evaluation_budgets=(2, 4, 100),
        ),
        seed=42,
    )

    template = FinalObservation(
        candidate_id="candidate-1",
        method="cx",
        instance_id="synthetic-mqap",
        instance_sha256="a" * 64,
        dataset_split="synthetic",
        repetition=0,
        run_id="run-1",
        seed=42,
        evaluator_moea_id="moead",
        budget_id="template-budget",
        requested_generations=result.requested_generations,
        objective_evaluations=result.evaluations,
        completed_generations=result.completed_generations,
        population_size=result.population_size,
        front=result.front,
        initial_population=result.initial_population,
        initial_objectives=result.initial_objectives,
        initial_population_group_id="run-1:synthetic-mqap:0",
    )
    observations = observations_from_checkpoints(
        template,
        {2: "budget-2", 4: "budget-4"},
        result.checkpoints,
    )

    assert run_count == 1
    assert [item.budget_id for item in observations] == ["budget-2", "budget-4"]
    assert [item.requested_evaluations for item in observations] == [2, 4]
    assert [item.checkpoint_generation for item in observations] == [1, 2]
    assert len({item.run_id for item in observations}) == 1
    assert np.array_equal(
        observations[0].initial_population, observations[1].initial_population
    )
    assert np.array_equal(
        observations[0].initial_objectives, observations[1].initial_objectives
    )
    assert np.array_equal(observations[0].initial_population, result.initial_population)
    assert np.array_equal(observations[0].initial_objectives, result.initial_objectives)

    unavailable = next(
        item for item in result.checkpoints if item.requested_evaluations == 100
    )
    assert not unavailable.captured
    with pytest.raises(ValueError, match="was not captured"):
        observations_from_checkpoints(template, {100: "budget-100"}, result.checkpoints)
