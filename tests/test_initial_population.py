"""Passive capture tests for the initial evaluated MOEA cohort."""

from types import SimpleNamespace

import numpy as np
import pytest

from mohh.moea.initial_population import (
    FixedPopulationSampling,
    InitialPopulationRecorder,
    fixed_population_sampling,
    record_initial_evaluation,
)


class Population:
    def __init__(self, decisions, objectives):
        self.values = {"X": decisions, "F": objectives}

    def get(self, key):
        return self.values[key]


def test_recorder_copies_only_the_initial_cohort_and_chains_callback():
    callback_batches = []
    recorder = InitialPopulationRecorder(callback_batches.append)
    first = Population([[0, 1], [1, 0]], [[1.0, 2.0], [2.0, 1.0]])
    second = Population([[1, 2]], [[3.0, 4.0]])

    recorder(first)
    recorder(second)

    first.values["X"][0][0] = 99
    assert recorder.solutions.tolist() == [[0, 1], [1, 0]]
    assert recorder.objectives.tolist() == [[1.0, 2.0], [2.0, 1.0]]
    assert callback_batches == [first, second]


def test_recorder_records_inconsistent_cohort_without_interrupting_pymoo():
    recorder = InitialPopulationRecorder()
    recorder(Population([[0, 1]], [[1.0, 2.0], [2.0, 1.0]]))

    assert recorder.solutions is None
    assert "matching rows" in recorder.capture_error


def test_algorithm_attachment_preserves_existing_callback():
    calls = []
    evaluator = SimpleNamespace(callback=calls.append)
    algorithm = SimpleNamespace(evaluator=evaluator)

    recorder = record_initial_evaluation(algorithm)
    population = Population([[0, 1]], [[1.0, 2.0]])
    evaluator.callback(population)

    assert recorder.solutions.tolist() == [[0, 1]]
    assert calls == [population]


def test_recorder_rejects_nonfinite_population():
    recorder = InitialPopulationRecorder()
    recorder(Population([[np.nan, 1.0]], [[1.0, 2.0]]))
    assert recorder.solutions is not None


def test_recorder_capture_failure_does_not_interrupt_evaluator_callback():
    calls = []
    recorder = InitialPopulationRecorder(calls.append)
    population = Population([[0, 1]], [[1.0, 2.0], [2.0, 1.0]])

    recorder(population)

    assert recorder.solutions is None
    assert "matching rows" in recorder.capture_error
    assert calls == [population]


def test_fixed_population_sampling_returns_defensive_exact_copy():
    source = np.array([[0, 1, 2], [2, 1, 0]], dtype=np.int32)
    sampler = fixed_population_sampling(source)
    source[:] = 9

    sampled = sampler.do(SimpleNamespace(n_var=3), 2).get("X")
    assert sampled.tolist() == [[0, 1, 2], [2, 1, 0]]
    sampled[:] = 7
    assert sampler.do(SimpleNamespace(n_var=3), 2).get("X").tolist() == [
        [0, 1, 2],
        [2, 1, 0],
    ]
    assert isinstance(sampler, FixedPopulationSampling)


@pytest.mark.parametrize(
    ("population", "problem_size", "requested_size", "message"),
    [
        ([[0, 1]], 2, 2, "different initial population size"),
        ([[0, 1], [1, 0]], 3, 2, "width does not match problem"),
        ([[0, 2], [1, 0]], 2, 2, "invalid decisions"),
        ([[0, 0], [1, 0]], 2, 2, "invalid permutations"),
    ],
)
def test_fixed_population_sampling_rejects_incompatible_cohorts(
    population, problem_size, requested_size, message
):
    sampler = fixed_population_sampling(np.asarray(population, dtype=np.int64))
    with pytest.raises(ValueError, match=message):
        sampler.do(SimpleNamespace(n_var=problem_size), requested_size)
