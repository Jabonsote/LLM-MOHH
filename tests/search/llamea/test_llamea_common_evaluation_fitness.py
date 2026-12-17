"""Prove LLaMEA and GE share the common evaluator and fitness protocol."""

from types import SimpleNamespace

import numpy as np

from mohh.evaluation import EvaluationContext, EvaluationSubject
from mohh.grammar.mapping_support import MappingResult
from mohh.moea.contracts import MoeaResult
from mohh.operators.permutation import permutation_pair
from mohh.search.ge import HistoricalPermutationEvaluator
from mohh.search.ge.core import Individual
from mohh.search.llamea import permutation_cohort_evaluator


def _runner(_operator: object, _problem: object, seed: int) -> MoeaResult:
    return MoeaResult(
        front=np.array([[0.0, 1.0], [1.0, 0.0]]),
        solutions=np.array([[0, 1], [1, 0]]),
        evaluations=1,
        generations=1,
        requested_generations=1,
        completed_generations=0,
        population_size=2,
        seed=seed,
        status="completed",
        initial_population=np.array([[0, 1], [1, 0]]),
        initial_objectives=np.array([[0.0, 1.0], [1.0, 0.0]]),
    )


def _context() -> EvaluationContext:
    return EvaluationContext(
        "shared-fit",
        ("train-1", "train-2"),
        "moead",
        42,
        "budget-shared",
    )


def _individual() -> Individual:
    mapping = MappingResult(
        phenotype=("cx",),
        genome=(0,),
        used_codons=1,
        codon_cursor=1,
        unique_codon_positions_used=(0,),
        expansions=1,
        nodes=1,
        wraps=0,
        depth=1,
        invalid=False,
        failure_reason=None,
    )
    return Individual((0,), mapping, None, 256, "shared")


def test_llamea_fitness_matches_ge_fitness_under_shared_evaluation():
    instances = {"train-1": SimpleNamespace(), "train-2": SimpleNamespace()}
    context = _context()

    ge = HistoricalPermutationEvaluator(instances, context, _runner)
    llamea = permutation_cohort_evaluator(
        lambda _candidate: permutation_pair("cx"),
        instances,
        context,
        _runner,
    )

    ge_fitness = ge((_individual(),))[0]
    subject = EvaluationSubject("shared", None, "sha256-shared")
    llamea_fitness = llamea((subject,))[0]

    assert llamea_fitness == ge_fitness
    assert llamea.ranking_snapshot is not None
    assert llamea.ranking_snapshot.candidate_ids == ("shared",)
    assert ge.ranking_snapshot is not None
    assert ge.ranking_snapshot.candidate_ids == ("shared",)
    assert ge.objective_evaluations == llamea.objective_evaluations
