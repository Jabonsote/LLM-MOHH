"""Integration coverage for one-run, multi-budget final observations."""

from itertools import permutations

import numpy as np
import pytest
from pymoo.core.mutation import Mutation  # type: ignore[import-untyped]
from pymoo.core.sampling import Sampling  # type: ignore[import-untyped]

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.adapters.pymoo_problem import PymooMQAP
from mohh.evaluation.final import FinalObservation, evaluate_final_frame
from mohh.evaluation.final_fronts import reference_hv_frame
from mohh.experiments.final_checkpoints import observations_from_checkpoints
from mohh.moea import default_moea_registry
from mohh.operators.permutation import permutation_pair
from mohh.problems.mqap import MQAP


class NoMutation(Mutation):  # type: ignore[misc]
    def _do(self, problem, values, **kwargs):  # type: ignore[no-untyped-def]
        return values


class AllPermutationSampling(Sampling):  # type: ignore[misc]
    """Provide every permutation so the synthetic frame has both objectives varied."""

    def _do(self, problem, n_samples, **kwargs):  # type: ignore[no-untyped-def]
        return np.asarray(list(permutations(range(problem.n_var)))[:n_samples])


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


def test_final_frame_pools_evaluators_and_keeps_budget_medians_per_configuration(
    monkeypatch,
):
    import mohh.moea.moead as moead_module
    import mohh.moea.pymoo_adapter as pymoo_adapter_module

    run_count = 0
    original_moead_minimize = moead_module.minimize
    original_pymoo_minimize = pymoo_adapter_module.minimize

    def count_run(original):
        def counted(*args, **kwargs):
            nonlocal run_count
            run_count += 1
            return original(*args, **kwargs)

        return counted

    monkeypatch.setattr(moead_module, "minimize", count_run(original_moead_minimize))
    monkeypatch.setattr(
        pymoo_adapter_module, "minimize", count_run(original_pymoo_minimize)
    )
    flow = np.asarray([[0, 3, 1], [3, 0, 2], [1, 2, 0]])
    distance = np.asarray([[0, 1, 3], [1, 0, 2], [3, 2, 0]])
    second_flow = np.asarray([[0, 1, 4], [1, 0, 3], [4, 3, 0]])
    problem = PymooMQAP(MQAP(distance, np.asarray([flow, second_flow])))
    budgets = {6: "budget-small", 12: "budget-large"}
    candidates = ("ge", "cx", "pmx")
    evaluators = ("moead", "nsga2")
    observations = []

    for method in candidates:
        for evaluator in evaluators:
            operator_name = method if method != "ge" else "ox"
            crossover = PermutationCrossover(permutation_pair(operator_name))
            sampling = AllPermutationSampling()
            if evaluator == "moead":
                result = MoeadAdapter(crossover, NoMutation(), sampling).run(
                    problem,
                    MoeadConfig(
                        partitions=5,
                        neighbors=2,
                        generations=2,
                        evaluation_budgets=tuple(budgets),
                    ),
                    seed=42,
                )
            else:
                result = nsga2_adapter(
                    NSGA2Config(
                        population_size=6,
                        generations=2,
                        evaluation_budgets=tuple(budgets),
                    ),
                    crossover,
                    NoMutation(),
                    sampling,
                ).run(problem, seed=42)

            candidate_id = f"{method}-candidate"
            template = FinalObservation(
                candidate_id=candidate_id,
                method=method,
                instance_id="synthetic-mqap",
                instance_sha256="a" * 64,
                dataset_split="synthetic",
                repetition=0,
                run_id=f"{candidate_id}-{evaluator}-run",
                seed=42,
                evaluator_moea_id=evaluator,
                budget_id="template-budget",
                requested_generations=result.requested_generations,
                objective_evaluations=result.evaluations,
                completed_generations=result.completed_generations,
                population_size=result.population_size,
                front=result.front,
                initial_population=result.initial_population,
                initial_objectives=result.initial_objectives,
                evaluation_configuration_id=f"{evaluator}-small-config",
                operator_artifact_id=f"{method}-operator",
                representative="Best" if method == "ge" else None,
            )
            observations.extend(
                observations_from_checkpoints(template, budgets, result.checkpoints)
            )

    assert run_count == len(candidates) * len(evaluators)
    assert len(observations) == len(candidates) * len(evaluators) * len(budgets)
    for method in candidates:
        for evaluator in evaluators:
            configuration_rows = [
                item
                for item in observations
                if item.method == method and item.evaluator_moea_id == evaluator
            ]
            assert len({item.run_id for item in configuration_rows}) == 1
            assert {item.budget_id for item in configuration_rows} == set(
                budgets.values()
            )

    by_budget = {}
    for budget_id in budgets.values():
        frame_observations = tuple(
            item for item in observations if item.budget_id == budget_id
        )
        frame = evaluate_final_frame(frame_observations, "ge_vs_classics")
        by_budget[budget_id] = frame

        assert frame.evaluator_moea_ids == evaluators
        assert len(frame.scores) == len(candidates) * len(evaluators)
        assert {
            (median.candidate_id, median.evaluator_moea_id)
            for median in frame.median_fronts
        } == {
            (item.candidate_id, item.evaluator_moea_id)
            for item in frame_observations
        }
        for median in frame.median_fronts:
            selected = next(
                item
                for item in frame_observations
                if item.candidate_id == median.candidate_id
                and item.evaluator_moea_id == median.evaluator_moea_id
            )
            assert np.array_equal(median.raw_front, selected.front)

    assert by_budget["budget-small"].budget_id != by_budget["budget-large"].budget_id
