"""Multi-generation GE fitness remains comparable through historical ranks."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.adapters.pymoo_problem import PymooProblem
from mohh.evaluation import EvaluationContext, EvaluationResult
from mohh.grammar import map_genome, parse_bnf
from mohh.infrastructure.checkpoints import (
    CheckpointIdentity,
    checkpoint_state,
    generation_snapshot,
    load_checkpoint,
    save_checkpoint,
)
from mohh.moea.contracts import MoeaResult
from mohh.moea.moead import MoeadAdapter, MoeadConfig
from mohh.moea.mutation import NoMutation
from mohh.problems.mqap import MQAP
from mohh.ranking import historical as historical_ranking
from mohh.search.ge import (
    GESearchConfig,
    HistoricalPermutationEvaluator,
    Individual,
    resume_ge,
    run_ge,
)
from mohh.search.ge.evaluator_checkpoint import resolve_candidate_instance_result


def _search_config(**values):
    values.setdefault("reject_duplicate_phenotypes", False)
    return GESearchConfig(**values)


def test_new_front_refreshes_parent_ranks_without_repeating_moea_runs():
    grammar = parse_bnf("<start> ::= cx")
    mapping = map_genome(grammar, (0, 0))
    population = tuple(
        Individual((0, 0), mapping, candidate_id=candidate_id)
        for candidate_id in ("parent-a", "parent-b", "child")
    )
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    fronts = iter((((1.0, 3.0),), ((3.0, 1.0),), ((4.0, 0.5),)))
    calls = []

    def run_moea(operator, instance, seed):
        calls.append(seed)
        front = np.asarray(next(fronts), dtype=np.float64)
        return MoeaResult(
            front,
            np.array([[0, 1]]),
            1,
            1,
            1,
            1,
            1,
            seed,
            "completed",
        )

    evaluator = HistoricalPermutationEvaluator(
        {"train-1": problem},
        EvaluationContext("run", ("train-1",), "moead", 7, "budget-v1"),
        run_moea,
    )
    parents = population[:2]
    initial_fitness = evaluator(parents)
    joint_fitness = evaluator(population)

    assert initial_fitness == (1.5, 1.5)
    assert len(joint_fitness) == 3
    assert evaluator.ranking_snapshot is not None
    assert set(evaluator.ranking_snapshot.fitness) == {
        "parent-a",
        "parent-b",
        "child",
    }
    assert evaluator.evaluation_count == 3
    assert len(calls) == 3


def test_historical_snapshot_ranks_only_the_requested_active_cohort():
    grammar = parse_bnf("<start> ::= cx")
    mapping = map_genome(grammar, (0, 0))
    candidates = tuple(
        Individual((0, 0), mapping, candidate_id=name)
        for name in ("parent", "child", "removed")
    )
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    fronts = iter((((1.0, 8.0),), ((4.0, 4.0),), ((10.0, 1.0),)))

    def run_moea(operator, instance, seed):
        front = np.asarray(next(fronts), dtype=np.float64)
        return MoeaResult(front, np.array([[0, 1]]), 1, 1, 1, 1, 1, seed, "completed")

    evaluator = HistoricalPermutationEvaluator(
        {"train-1": problem},
        EvaluationContext("run", ("train-1",), "moead", 7, "budget-v1"),
        run_moea,
    )
    evaluator(candidates)
    evaluator((candidates[0], candidates[1]))

    snapshot = evaluator.ranking_snapshot
    assert snapshot is not None
    assert snapshot.candidate_ids == ("parent", "child")
    assert "removed" not in snapshot.instance_ranks["train-1"]
    assert snapshot.instance_nadirs["train-1"].tolist() == [10.0, 8.0]


def test_cached_call_ranks_the_cohort_once(monkeypatch):
    grammar = parse_bnf("<start> ::= cx")
    mapping = map_genome(grammar, (0, 0))
    population = tuple(
        Individual((0, 0), mapping, candidate_id=name)
        for name in ("candidate-a", "candidate-b")
    )
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )

    def run_moea(operator, instance, seed):
        return MoeaResult(
            np.array([[1.0, 3.0], [3.0, 1.0]]),
            np.array([[0, 1], [1, 0]]),
            1,
            1,
            1,
            1,
            1,
            seed,
            "completed",
        )

    evaluator = HistoricalPermutationEvaluator(
        {"train-1": problem},
        EvaluationContext("run", ("train-1",), "moead", 7, "budget-v1"),
        run_moea,
    )
    calls = 0
    original_rank = historical_ranking.rank_archives

    def count_rank(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_rank(*args, **kwargs)

    monkeypatch.setattr(historical_ranking, "rank_archives", count_rank)
    evaluator(population)
    assert calls == 1
    evaluator(population)

    assert calls == 1
    evaluator(population[:1])
    assert calls == 2
    assert evaluator.evaluation_count == 2


def _real_moead_ge_evaluator():
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    context = EvaluationContext("real-ge", ("train-1",), "moead", 11, "tiny")
    moea_config = MoeadConfig(partitions=1, neighbors=2, generations=1)
    invoked_operators = []

    def run_moea(operator, instance, seed):
        invoked_operators.append(operator.__name__)
        adapter = MoeadAdapter(PermutationCrossover(operator), NoMutation())
        return adapter.run(PymooProblem(instance), moea_config, seed)

    evaluator = HistoricalPermutationEvaluator({"train-1": problem}, context, run_moea)
    return evaluator, invoked_operators


def test_real_moead_ge_checkpoint_resume_matches_continuous_search(tmp_path):
    grammar_file = (
        Path(__file__).parent / "fixtures/grammars/synthetic_composition_v1.bnf"
    )
    grammar = parse_bnf(grammar_file.read_text(encoding="utf-8"))
    config = _search_config(
        population_size=2,
        genome_length=2,
        generations=2,
        mutation_probability=0.0,
    )
    continuous_evaluator, continuous_operators = _real_moead_ge_evaluator()
    continuous = run_ge(grammar, config, seed=42, evaluate=continuous_evaluator)
    resumed_data = _run_checkpointed_ge(grammar, config, tmp_path)
    _assert_real_ge_resume(
        (resumed_data[0], continuous),
        (resumed_data[1], continuous_evaluator),
        (continuous_operators, resumed_data[2], resumed_data[3]),
    )


def _run_checkpointed_ge(grammar, config, tmp_path):
    prefix_evaluator, prefix_operators = _real_moead_ge_evaluator()
    snapshots = []
    run_ge(
        grammar,
        replace(config, generations=1),
        seed=42,
        evaluate=prefix_evaluator,
        on_generation=snapshots.append,
    )
    identity = CheckpointIdentity("ge-real-moead-resume", "ge-protocol-1")
    checkpoint = tmp_path / "ge-real-moead.json"
    save_checkpoint(
        checkpoint, identity=identity, state=checkpoint_state(snapshots[-1])
    )
    _, state = load_checkpoint(checkpoint, expected_identity=identity)
    resumed_evaluator, resumed_operators = _real_moead_ge_evaluator()
    resumed = resume_ge(
        grammar,
        config,
        generation_snapshot(state),
        seed=42,
        evaluate=resumed_evaluator,
    )
    return resumed, resumed_evaluator, prefix_operators, resumed_operators


def _assert_real_ge_resume(
    results,
    evaluators,
    operator_calls,
):
    resumed, continuous = results
    resumed_evaluator, continuous_evaluator = evaluators
    continuous_operators, prefix_operators, resumed_operators = operator_calls
    assert resumed == continuous
    assert resumed_evaluator.objective_evaluations == (
        continuous_evaluator.objective_evaluations
    )
    assert resumed_evaluator.objective_evaluations > 0
    assert all(len(item.mapping.phenotype or ()) == 2 for item in resumed.population)
    assert resumed_evaluator.snapshot_state() == continuous_evaluator.snapshot_state()
    assert "composed" in continuous_operators
    assert prefix_operators + resumed_operators == continuous_operators


def test_historical_evaluator_rejects_duplicate_candidate_occurrences():
    grammar = parse_bnf("<start> ::= cx")
    mapping = map_genome(grammar, (0, 0))
    candidate = Individual((0, 0), mapping, candidate_id="same")
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    evaluator = HistoricalPermutationEvaluator(
        {"train-1": problem},
        EvaluationContext("run", ("train-1",), "moead", 7, "budget-v1"),
        lambda operator, instance, seed: None,
    )

    with pytest.raises(ValueError, match="unique"):
        evaluator((candidate, candidate))


def test_incomplete_candidate_instance_data_is_rejected_before_ledger_publish():
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    context = EvaluationContext("run", ("train-1",), "moead", 7, "budget-v1")
    evaluator = HistoricalPermutationEvaluator(
        {"train-1": problem}, context, lambda *_: None
    )
    result = EvaluationResult("candidate", context, {"train-1": np.array([[1, 2]])}, 1)

    with pytest.raises(ValueError, match="per-instance results"):
        evaluator._publish([result], {"candidate": (0, 0)}, ("candidate",))

    state = evaluator.snapshot_state()
    assert state["genomes"] == {}
    assert state["candidate_instance_results"] == {}


def test_historical_evaluator_restores_archives_without_re_evaluation():
    grammar = parse_bnf("<start> ::= cx")
    mapping = map_genome(grammar, (0, 0))
    candidates = tuple(
        Individual((0, 0), mapping, candidate_id=f"candidate-{index}")
        for index in range(2)
    )
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    calls = []

    def run_moea(operator, instance, seed):
        calls.append(seed)
        return MoeaResult(
            np.array([[float(len(calls)), 3.0]]),
            np.array([[0, 1]]),
            1,
            1,
            1,
            1,
            1,
            seed,
            "completed",
        )

    context = EvaluationContext("run", ("train-1",), "moead", 7, "budget-v1")
    evaluator = HistoricalPermutationEvaluator({"train-1": problem}, context, run_moea)
    fitness = evaluator(candidates)
    state = json.loads(json.dumps(evaluator.snapshot_state()))
    restored = HistoricalPermutationEvaluator({"train-1": problem}, context, run_moea)

    restored.restore_state(state)

    assert restored.refresh(candidates) == fitness
    assert restored.evaluation_count == evaluator.evaluation_count == 2
    assert len(calls) == 2


@pytest.mark.parametrize("dtype", [np.float32, np.int16, np.uint32])
def test_checkpoint_resolves_candidate_instance_solutions_without_rounding(dtype):
    grammar = parse_bnf("<start> ::= cx")
    mapping = map_genome(grammar, (0, 0))
    candidate = Individual((0, 0), mapping, candidate_id="candidate-a")
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    solutions = np.array([[1.0, 2.0]], dtype=dtype)
    front = np.array([[1.2345678901234567, 2.0]], dtype=np.float64)

    evaluator = HistoricalPermutationEvaluator(
        {"train-1": problem},
        EvaluationContext("run", ("train-1",), "moead", 7, "budget-v1"),
        lambda *_: MoeaResult(front, solutions, 1, 1, 1, 1, 1, 7, "completed"),
    )
    evaluator((candidate,))
    state = json.loads(json.dumps(evaluator.snapshot_state()))
    assert (
        state["candidate_instance_results"]["candidate-a"]["train-1"]["solutions_dtype"]
        == solutions.dtype.str
    )
    resolved = resolve_candidate_instance_result(
        state,
        EvaluationContext("run", ("train-1",), "moead", 7, "budget-v1"),
        "candidate-a",
        "train-1",
    )

    assert state["schema"] == "ge-historical-evaluator-6"
    assert np.array_equal(resolved.solutions, solutions)
    assert resolved.solutions.dtype == solutions.dtype
    assert resolved.weak_non_dominated == 1
    assert resolved.unique_solutions == 1
    assert resolved.strong_non_dominated == 1
    with pytest.raises(TypeError):
        evaluator.candidate_instance_results["candidate-a"]["train-1"] = resolved


def test_historical_evaluator_rejects_state_for_another_context():
    context = EvaluationContext("run", ("train-1",), "moead", 7, "budget-v1")
    different_context = EvaluationContext(
        "other-run", ("train-1",), "moead", 7, "budget-v1"
    )
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    source = HistoricalPermutationEvaluator(
        {"train-1": problem}, context, lambda *_: None
    )
    target = HistoricalPermutationEvaluator(
        {"train-1": problem}, different_context, lambda *_: None
    )

    with pytest.raises(ValueError, match="context"):
        target.restore_state(source.snapshot_state())


def test_checkpoint_resume_restores_historical_ranking_without_replaying_prefix():
    grammar = parse_bnf("<start> ::= cx")
    config = _search_config(population_size=4, genome_length=3, generations=3)
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    context = EvaluationContext("run", ("train-1",), "moead", 7, "budget-v1")
    continuous_calls = []

    def runner_for(calls):
        def run_moea(operator, instance, seed):
            calls.append(seed)
            return MoeaResult(
                np.array([[1.0, 2.0]]),
                np.array([[0, 1]]),
                1,
                1,
                1,
                1,
                1,
                seed,
                "completed",
            )

        return run_moea

    continuous_evaluator = HistoricalPermutationEvaluator(
        {"train-1": problem}, context, runner_for(continuous_calls)
    )
    continuous = run_ge(grammar, config, seed=9, evaluate=continuous_evaluator)

    prefix_calls = []
    prefix_evaluator = HistoricalPermutationEvaluator(
        {"train-1": problem}, context, runner_for(prefix_calls)
    )
    snapshots = []
    run_ge(
        grammar,
        _search_config(population_size=4, genome_length=3, generations=1),
        seed=9,
        evaluate=prefix_evaluator,
        on_generation=snapshots.append,
    )
    resumed_calls = []
    resumed_evaluator = HistoricalPermutationEvaluator(
        {"train-1": problem}, context, runner_for(resumed_calls)
    )
    resumed = resume_ge(
        grammar,
        config,
        snapshots[-1],
        seed=9,
        evaluate=resumed_evaluator,
    )

    assert resumed == continuous
    assert len(prefix_calls) == 6
    assert len(resumed_calls) == 4
    assert len(continuous_calls) == 10
    assert resumed_evaluator.evaluation_count == continuous_evaluator.evaluation_count


@pytest.mark.parametrize(
    ("corruption", "message"),
    [
        ("archive_context", "archive context"),
        ("missing_candidate_count", "counts and candidates"),
        ("wrong_total_count", "counts and candidates"),
        ("boolean_codon", "codons"),
        ("unknown_archive", "archives are invalid"),
        ("missing_instance_result", "candidate instances are invalid"),
    ],
)
def test_evaluator_restore_rejects_inconsistent_checkpoint(corruption, message):
    source = _populated_evaluator()
    state = source.snapshot_state()
    if corruption == "archive_context":
        state["archives"]["train-1"]["context_id"] = "wrong-context"
    elif corruption == "missing_candidate_count":
        state["evaluations_by_candidate"].clear()
    elif corruption == "wrong_total_count":
        state["evaluation_count"] += 1
    elif corruption == "boolean_codon":
        state["genomes"]["checkpoint-candidate"] = [True]
    elif corruption == "missing_instance_result":
        state["candidate_instance_results"]["checkpoint-candidate"].clear()
    else:
        state["archives"]["unknown"] = state["archives"].pop("train-1")
    target = _populated_evaluator()

    with pytest.raises(ValueError, match=message):
        target.restore_state(state)


def _populated_evaluator():
    grammar = parse_bnf("<start> ::= cx")
    mapping = map_genome(grammar, (1, 1))
    candidate = Individual((1, 1), mapping, candidate_id="checkpoint-candidate")
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )

    def run_moea(operator, instance, seed):
        return MoeaResult(
            np.array([[1.0, 2.0]]),
            np.array([[0, 1]]),
            1,
            1,
            1,
            1,
            1,
            seed,
            "completed",
        )

    evaluator = HistoricalPermutationEvaluator(
        {"train-1": problem},
        EvaluationContext("run", ("train-1",), "moead", 7, "budget-v1"),
        run_moea,
    )
    evaluator((candidate,))
    return evaluator
