"""Preflight and rollback helpers for GE checkpoint restoration."""

import math
from collections.abc import Mapping

import numpy as np

from mohh.search.ge.contracts import Evaluator, RefreshableEvaluator
from mohh.search.ge.models import GEGenerationSnapshot


def restore_rng(seed: int, state: object) -> np.random.Generator:
    """Validate RNG state on a temporary generator before restoring search state."""
    rng = np.random.default_rng(seed)
    if not isinstance(state, Mapping):
        raise ValueError("snapshot RNG state must be a mapping")
    try:
        rng.bit_generator.state = dict(state)
    except (TypeError, ValueError, KeyError) as error:
        raise ValueError("snapshot RNG state is invalid") from error
    return rng


def restore_evaluator(evaluate: Evaluator, snapshot: GEGenerationSnapshot) -> None:
    """Restore evaluator state and roll back if its ranking disagrees with GE."""
    restore = getattr(evaluate, "restore_state", None)
    if snapshot.evaluation_state is None:
        if callable(restore):
            raise ValueError("snapshot does not contain evaluator history")
        return
    if not callable(restore):
        raise ValueError("evaluator cannot restore the snapshot history")
    capture = getattr(evaluate, "snapshot_state", None)
    if not callable(capture):
        raise ValueError("evaluator cannot roll back a failed state restoration")
    previous_state = capture()
    try:
        restore(snapshot.evaluation_state)
        _validate_ranking(evaluate, snapshot)
    except Exception:
        restore(previous_state)
        raise


def _validate_ranking(evaluate: Evaluator, snapshot: GEGenerationSnapshot) -> None:
    if not isinstance(evaluate, RefreshableEvaluator):
        return
    ranking = getattr(evaluate, "ranking_snapshot", None)
    expected = tuple(_fitness(item.fitness) for item in snapshot.population)
    actual = (
        evaluate.refresh(snapshot.population)
        if ranking is None
        else tuple(
            ranking.fitness.get(item.candidate_id) for item in snapshot.population
        )
    )
    if actual != expected:
        raise ValueError("snapshot fitness does not match restored evaluator state")


def _fitness(value: float | None) -> float:
    if value is None or not math.isfinite(value):
        raise ValueError("snapshot population must have evaluated fitness")
    return float(value)
