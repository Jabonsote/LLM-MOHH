"""Line-by-line protocol checks for shared GE, LLaMEA, and final evaluation."""

import hashlib
from types import SimpleNamespace

import numpy as np

from mohh.evaluation import EvaluationContext, EvaluationSubject
from mohh.evaluation.final import FinalObservation, evaluate_final_frame
from mohh.grammar import parse_bnf
from mohh.grammar.mapping_support import MappingResult
from mohh.moea.contracts import MoeaResult
from mohh.operators.permutation import permutation_pair
from mohh.search.ge import GESearchConfig, HistoricalPermutationEvaluator, run_ge
from mohh.search.ge.core import Individual
from mohh.search.llamea import permutation_cohort_evaluator


class _PendingEvaluator:
    """Fake evaluator that only evaluates candidates not seen before."""

    def __init__(self) -> None:
        self._fitness = {}
        self._count = 0

    def __call__(self, population) -> tuple[float, ...]:
        values = []
        for item in population:
            if item.candidate_id not in self._fitness:
                self._count += 1
                self._fitness[item.candidate_id] = float(sum(item.genome) % 5)
            values.append(self._fitness[item.candidate_id])
        return tuple(values)

    @property
    def objective_evaluations(self) -> int:
        return self._count


def test_ge_generation_sequence_evaluates_only_pending_offspring():
    grammar = parse_bnf("<start> ::= cx | pmx | ox")
    config = GESearchConfig(
        population_size=2,
        genome_length=4,
        generations=1,
        offspring_size=2,
        crossover_probability=1.0,
        mutation_probability=0.0,
        reject_duplicate_phenotypes=False,
    )
    evaluator = _PendingEvaluator()

    result = run_ge(grammar, config, seed=42, evaluate=evaluator)

    assert len(result.variation_events) == config.generations
    assert result.candidate_evaluations == config.population_size + (
        config.population_size + config.offspring_size
    )
    expected_objective_evaluations = config.population_size + config.offspring_size
    assert result.objective_evaluations == expected_objective_evaluations
    assert len(result.population) == config.population_size
    assert tuple(result.population) == tuple(
        sorted(result.population, key=lambda item: item.fitness)
    )


def _mapping_result():
    return MappingResult(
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


def _queue_runner(fronts):
    index = 0

    def runner(_operator, _problem, seed):
        nonlocal index
        front = np.asarray(fronts[index], dtype=np.float64)
        index += 1
        return MoeaResult(
            front=front,
            solutions=np.array([[0, 1]], dtype=np.int64),
            evaluations=1,
            generations=1,
            requested_generations=1,
            completed_generations=1,
            population_size=1,
            seed=seed,
            status="completed",
            initial_population=np.array([[0, 1]], dtype=np.int64),
            initial_objectives=np.array([[0.0, 1.0]]),
        )

    return runner


def _shared_context():
    return EvaluationContext(
        "line-by-line-shared",
        ("train-1",),
        "moead",
        42,
        "budget-shared",
    )


def _individual(candidate_id):
    return Individual(
        genome=(0,),
        mapping=_mapping_result(),
        codon_values=256,
        candidate_id=candidate_id,
    )


def test_llamea_fitness_snapshot_matches_ge_fitness_snapshot_line_by_line():
    instances = {"train-1": SimpleNamespace()}
    context = _shared_context()
    fronts = (
        [[0.0, 3.0]],
        [[1.0, 1.0]],
        [[3.0, 0.0]],
    )

    ge = HistoricalPermutationEvaluator(instances, context, _queue_runner(fronts))
    llamea = permutation_cohort_evaluator(
        lambda _candidate: permutation_pair("cx"),
        instances,
        context,
        _queue_runner(fronts),
    )
    candidate_ids = ("a", "b", "c")
    ge_fitness = ge(tuple(_individual(candidate_id) for candidate_id in candidate_ids))
    subjects = tuple(
        EvaluationSubject(candidate_id, None, f"sha-{candidate_id}")
        for candidate_id in candidate_ids
    )
    llamea_fitness = llamea(subjects)

    assert llamea_fitness == ge_fitness
    assert llamea.objective_evaluations == ge.objective_evaluations

    ge_snapshot = ge.ranking_snapshot
    llamea_snapshot = llamea.ranking_snapshot
    assert ge_snapshot is not None
    assert llamea_snapshot is not None
    assert ge_snapshot.candidate_ids == llamea_snapshot.candidate_ids
    assert dict(ge_snapshot.fitness) == dict(llamea_snapshot.fitness)
    assert dict(ge_snapshot.instance_ranks["train-1"]) == dict(
        llamea_snapshot.instance_ranks["train-1"]
    )
    assert dict(ge_snapshot.instance_hypervolumes["train-1"]) == dict(
        llamea_snapshot.instance_hypervolumes["train-1"]
    )
    np.testing.assert_array_equal(
        ge_snapshot.instance_nadirs["train-1"],
        llamea_snapshot.instance_nadirs["train-1"],
    )


def _same_front_observation(method, instance):
    front = np.asarray([[0.0, 1.0], [1.0, 0.0]])
    return FinalObservation(
        candidate_id=method,
        method=method,
        instance_id=instance,
        instance_sha256=hashlib.sha256(instance.encode()).hexdigest(),
        dataset_split="synthetic",
        repetition=0,
        run_id=f"{method}-{instance}-0",
        seed=500,
        evaluator_moea_id="moead-v1",
        budget_id="budget-small-v1",
        requested_generations=1,
        objective_evaluations=4,
        completed_generations=1,
        population_size=4,
        front=front,
    )


def test_ge_and_llamea_final_frames_are_identical_for_identical_fronts():
    observations = tuple(
        _same_front_observation(method, instance)
        for method in ("ge", "llamea")
        for instance in ("instance-0", "instance-1")
    )

    frame = evaluate_final_frame(observations, "llamea_vs_ge")

    scores = {(score.candidate_id, score.instance_id): score for score in frame.scores}
    medians = {
        (median.candidate_id, median.instance_id): median
        for median in frame.median_fronts
    }
    for instance_id in ("instance-0", "instance-1"):
        assert (
            scores[("ge", instance_id)].hypervolume
            == scores[("llamea", instance_id)].hypervolume
        )
        np.testing.assert_array_equal(
            medians[("ge", instance_id)].raw_front,
            medians[("llamea", instance_id)].raw_front,
        )
        np.testing.assert_array_equal(
            medians[("ge", instance_id)].normalized_front,
            medians[("llamea", instance_id)].normalized_front,
        )
