"""Passive capture tests for the initial evaluated MOEA cohort."""

from types import SimpleNamespace

import numpy as np
import pytest

from mohh.moea.initial_population import (
    InitialPopulationRecorder,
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


def test_recorder_rejects_inconsistent_evaluated_cohort():
    recorder = InitialPopulationRecorder()
    with pytest.raises(ValueError, match="matching rows"):
        recorder(Population([[0, 1]], [[1.0, 2.0], [2.0, 1.0]]))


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
    with pytest.raises(ValueError, match="finite matrix"):
        recorder(Population([[np.nan, 1.0]], [[1.0, 2.0]]))
