"""Contract tests for checkpoint preflight and evaluator rollback edges."""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from mohh.grammar import parse_bnf
from mohh.search.ge import GESearchConfig, run_ge
from mohh.search.ge.resume_validation import restore_evaluator, restore_rng


def _search_config(**values):
    values.setdefault("population_size", 6)
    values.setdefault("genome_length", 16)
    values.setdefault("generations", 2)
    values.setdefault("offspring_size", 2)
    values.setdefault("reject_duplicate_phenotypes", False)
    return GESearchConfig(**values)


def _snapshot(
    evaluate=lambda population: tuple(float(i) for i, _ in enumerate(population)),
):
    snapshots = []
    run_ge(
        parse_bnf("<start> ::= x"),
        _search_config(population_size=2, genome_length=2, generations=1),
        seed=19,
        evaluate=evaluate,
        on_generation=snapshots.append,
    )
    return snapshots[0]


@pytest.mark.parametrize("state", [None, [], "state", {"unknown": 1}])
def test_rng_restore_rejects_invalid_state_without_mutating_input(state):
    original = state.copy() if isinstance(state, dict) else state

    with pytest.raises(ValueError, match="RNG state"):
        restore_rng(19, state)

    assert state == original


def test_rng_restore_accepts_a_valid_state_and_continues_exact_sequence():
    source = np.random.default_rng(19)
    source.random(4)
    saved_state = deepcopy(source.bit_generator.state)
    original_state = deepcopy(saved_state)
    expected = source.random(3)

    restored = restore_rng(999, saved_state)

    assert np.array_equal(restored.random(3), expected)
    assert saved_state == original_state


def test_checkpoint_without_evaluator_history_rejects_stateful_evaluator():
    snapshot = _snapshot()
    evaluator = _StatefulEvaluator()
    previous = evaluator.snapshot_state()

    with pytest.raises(ValueError, match="does not contain evaluator history"):
        restore_evaluator(evaluator, snapshot)

    assert evaluator.snapshot_state() == previous
    assert evaluator.restore_calls == 0


def test_checkpoint_history_requires_restore_and_rollback_capabilities():
    snapshot = replace(_snapshot(), evaluation_state={"value": "checkpoint"})

    with pytest.raises(ValueError, match="cannot restore"):
        restore_evaluator(lambda population: (), snapshot)

    class RestoreOnly:
        def restore_state(self, state):
            raise AssertionError("preflight must not invoke restore")

    with pytest.raises(ValueError, match="cannot roll back"):
        restore_evaluator(RestoreOnly(), snapshot)


def test_failed_ranking_validation_rolls_evaluator_back_to_live_state():
    snapshot = replace(_snapshot(), evaluation_state={"fitness": {"restored": 1.0}})
    evaluator = _StatefulEvaluator()
    evaluator.restore_state({"fitness": {"live": 5.0}})
    before = evaluator.snapshot_state()
    restore_calls_before = evaluator.restore_calls

    with pytest.raises(ValueError, match="fitness does not match"):
        restore_evaluator(evaluator, snapshot)

    assert evaluator.snapshot_state() == before
    assert evaluator.restore_calls == restore_calls_before + 2


class _StatefulEvaluator:
    def __init__(self):
        self.values = {"initial": 0.0}
        self.restore_calls = 0

    def __call__(self, population):
        return tuple(0.0 for _ in population)

    def snapshot_state(self):
        return {"fitness": dict(self.values)}

    def restore_state(self, state):
        self.restore_calls += 1
        self.values = dict(state["fitness"])

    def refresh(self, population):
        return tuple(0.0 for _ in population)

    @property
    def ranking_snapshot(self):
        return SimpleNamespace(fitness=self.values)
