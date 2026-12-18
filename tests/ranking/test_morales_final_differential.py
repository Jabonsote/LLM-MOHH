"""Differential checks against the pinned Morales final-evaluation source."""

import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mohh.evaluation.final import FRAME_METHODS, evaluate_final_frames
from tests.evaluation.test_final_evaluation import _multi_evaluator_observations
from tests.reference.final_protocol import assert_morales_frame
from tests.reference.morales_source import load_morales_final_functions

REFERENCE_ROOT = os.getenv("MORALES_REFERENCE_ROOT")
REFERENCE_AVAILABLE = REFERENCE_ROOT is not None and Path(REFERENCE_ROOT).is_dir()


@pytest.mark.skipif(
    not REFERENCE_AVAILABLE, reason="pinned Morales checkout unavailable"
)
@pytest.mark.parametrize("objective_count,run_count", [(2, 3), (2, 4), (3, 3), (4, 4)])
def test_final_frames_match_pinned_morales_procedure(objective_count, run_count):
    _assert_matches_reference(objective_count, run_count)


@pytest.mark.skipif(
    not REFERENCE_AVAILABLE, reason="pinned Morales checkout unavailable"
)
def test_final_median_ties_match_reference_in_experiment_order():
    _assert_matches_reference(2, 4, tied_runs=True)


def _assert_matches_reference(objective_count, run_count, tied_runs=False):
    reference = load_morales_final_functions(Path(REFERENCE_ROOT))
    observations = _repeated_observations(objective_count, run_count, tied_runs)
    results = evaluate_final_frames(observations)

    for frame_id, result in results.items():
        selected = tuple(
            item for item in observations if item.method in FRAME_METHODS[frame_id]
        )
        assert_morales_frame(result, selected, reference)


def _repeated_observations(objective_count, run_count, tied_runs):
    observations = []
    for item in _multi_evaluator_observations():
        front = _expand_objectives(item.front, objective_count)
        objectives = _expand_objectives(item.initial_objectives, objective_count)
        for repetition in range(run_count):
            shift = np.asarray(
                [0.07 * repetition, -0.03 * repetition]
                + [0.02 * repetition] * (objective_count - 2)
            )
            if (
                tied_runs
                and item.candidate_id == "ge-best"
                and item.evaluator_moea_id == "moead"
                and repetition == 1
            ):
                shift = np.zeros(objective_count)
            observations.append(
                replace(
                    item,
                    repetition=repetition,
                    run_id=f"{item.run_id}-rep-{repetition}",
                    seed=item.seed + 1000 * repetition,
                    front=front + shift,
                    initial_objectives=objectives,
                    initial_population_group_id=(
                        f"{item.instance_id}-repetition-{repetition}"
                    ),
                )
            )
    return tuple(observations)


def _expand_objectives(values, objective_count):
    expanded = np.asarray(values, dtype=np.float64)
    while expanded.shape[1] < objective_count:
        index = expanded.shape[1]
        extra = (
            (index + 1) * 0.3 * expanded[:, 0]
            + (index + 2) * 0.1 * expanded[:, 1]
            + index
        )
        expanded = np.column_stack((expanded, extra))
    return expanded
