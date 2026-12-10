"""Offline reproduction of a non-degenerate GE-vs-classics final frame.

The ``ge_vs_classics`` frame only requires the grammar-derived GE operator and
the trusted classical operators (CX/PMX); none of them invoke an LLM or a sandbox.
This closes the recorded ``ge_vs_classics`` zero-width-scale blocker with
reproducible evidence on the reserved held-out KC test split.
"""

from pathlib import Path

import numpy as np

from mohh.evaluation.final import evaluate_final_frame
from mohh.problems.kc import load_kc
from tests.integration.smoke_configuration import (
    REFERENCE_CHECKOUT,
    TEST_DIRECTORY,
    selected_test_instances,
)
from tests.integration.smoke_evaluation import evaluate_ge_vs_classics_instances
from tests.integration.smoke_searches import generate_ge_candidate

GRAMMAR_PATH = Path("configs/validation/ge-final-smoke.bnf")
EXPECTED_BUDGETS = {
    "nominal-evaluations-8",
    "nominal-evaluations-16",
    "nominal-evaluations-24",
}


def _observations() -> tuple:
    files = selected_test_instances(TEST_DIRECTORY)
    instances = {path.name: load_kc(path) for path in files}
    ge_operator, _details = generate_ge_candidate(
        GRAMMAR_PATH.read_text(encoding="utf-8")
    )
    return evaluate_ge_vs_classics_instances(files, instances, ge_operator)


def _cohorts_by_budget(observations: tuple) -> dict[str, tuple]:
    cohorts: dict[str, tuple] = {}
    for observation in observations:
        cohorts.setdefault(observation.budget_id, []).append(observation)
    return {budget: tuple(items) for budget, items in cohorts.items()}


@REFERENCE_CHECKOUT
def test_offline_ge_vs_classics_frame_is_non_degenerate():
    observations = _observations()
    assert {item.method for item in observations} == {"ge", "cx", "pmx"}

    cohorts = _cohorts_by_budget(observations)
    assert set(cohorts) == EXPECTED_BUDGETS
    reserved_instances = {path.name for path in selected_test_instances(TEST_DIRECTORY)}

    for budget_id, cohort in cohorts.items():
        frame = evaluate_final_frame(cohort, "ge_vs_classics")
        assert frame.instance_diagnostics == {}, budget_id
        assert set(frame.instance_bounds) == reserved_instances
        assert len(frame.scores) == len(cohort)
        assert all(np.isfinite(score.hypervolume) for score in frame.scores)
        assert frame.median_fronts
        assert set(frame.candidate_ids) == {"cx", "ge", "pmx"}


@REFERENCE_CHECKOUT
def test_ge_and_classical_operators_diverge_on_test_instances():
    observations = _observations()
    fronts: dict[tuple, dict[str, bytes]] = {}
    for item in observations:
        key = (
            item.instance_id,
            item.repetition,
            item.evaluator_moea_id,
            item.budget_id,
        )
        fronts.setdefault(key, {}).setdefault(item.candidate_id, item.front.tobytes())

    divergences = [
        len(set(by_candidate.values())) > 1
        for by_candidate in fronts.values()
        if set(by_candidate) == {"ge", "cx", "pmx"}
    ]
    assert divergences
    assert any(divergences), "GE and classical fronts must not all collapse identically"
