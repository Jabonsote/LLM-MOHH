"""Multi-generation GE fitness remains comparable through historical ranks."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.adapters.pymoo_problem import PymooProblem
from mohh.evaluation import (
    EvaluationContext,
    EvaluationResult,
    InitialPopulationSnapshot,
)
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
from mohh.search.ge._evaluator_checkpoint_resolvers import (
    resolve_candidate_instance_result,
    resolve_initial_population,
)
from mohh.search.ge.evaluator_checkpoint import decode_state


def _search_config(**values):
    values.setdefault("population_size", 6)
    values.setdefault("genome_length", 16)
    values.setdefault("generations", 2)
    values.setdefault("offspring_size", 2)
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
            initial_population=np.array([[0, 1]]),
            initial_objectives=np.array([[1.0, 2.0]]),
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
    assert set(evaluator.initial_populations) == {"train-1"}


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
            initial_population=np.array([[0, 1]]),
            initial_objectives=np.array([[1.0, 2.0]]),
        )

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


def test_repeated_candidate_context_rejects_changed_initial_population_atomically():
    grammar = parse_bnf("<start> ::= cx")
    mapping = map_genome(grammar, (0, 0))
    candidates = tuple(
        Individual((0, 0), mapping, candidate_id=name)
        for name in ("candidate-a", "candidate-b")
    )
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    calls = 0

    def run_moea(operator, instance, seed):
        nonlocal calls
        calls += 1
        initial = np.array([[0, 1]]) if calls == 1 else np.array([[1, 0]])
        return MoeaResult(
            np.array([[float(calls), 3.0]]),
            np.array([[0, 1]]),
            1,
            1,
            1,
            1,
            1,
            seed,
            "completed",
            initial_population=initial,
            initial_objectives=np.array([[1.0, 2.0]]),
        )

    evaluator = HistoricalPermutationEvaluator(
        {"train-1": problem},
        EvaluationContext("run", ("train-1",), "moead", 7, "budget-v1"),
        run_moea,
    )
    evaluator((candidates[0],))
    before = json.loads(json.dumps(evaluator.snapshot_state()))
    with pytest.raises(ValueError, match="initial population changed"):
        evaluator((candidates[1],))
    assert evaluator.snapshot_state() == before
    assert set(evaluator.candidate_instance_results) == {"candidate-a"}


def test_initial_population_checkpoint_round_trip_preserves_identity_and_arrays():
    grammar = parse_bnf("<start> ::= cx")
    candidate = Individual((0, 0), map_genome(grammar, (0, 0)), candidate_id="one")
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    initial = np.array([[0, 1], [1, 0]], dtype=np.uint32)
    objectives = np.array([[1.0, 2.0], [2.0, 1.0]])
    evaluator = HistoricalPermutationEvaluator(
        {"train-1": problem},
        EvaluationContext("run", ("train-1",), "moead", 7, "budget-v1"),
        lambda *_: MoeaResult(
            np.array([[1.0, 2.0]]),
            np.array([[0, 1]]),
            1,
            1,
            1,
            1,
            2,
            7,
            "completed",
            initial_population=initial,
            initial_objectives=objectives,
        ),
    )
    evaluator((candidate,))
    state = json.loads(json.dumps(evaluator.snapshot_state()))
    assert state["schema"] == "ge-historical-evaluator-with-ranking-indicator-v1"
    assert list(state["initial_populations"]) == ["train-1"]
    resolved = resolve_initial_population(
        state,
        EvaluationContext("run", ("train-1",), "moead", 7, "budget-v1"),
        "train-1",
    )
    assert resolved.population.dtype == initial.dtype
    assert resolved.population.shape == initial.shape
    assert resolved.objectives.shape == objectives.shape
    assert np.array_equal(resolved.population, initial)
    assert np.array_equal(resolved.objectives, objectives)
    assert (
        resolved.content_sha256
        == state["initial_populations"]["train-1"]["content_sha256"]
    )
    assert not resolved.population.flags.writeable
    assert not resolved.objectives.flags.writeable
    with pytest.raises(ValueError):
        resolved.population.setflags(write=True)
    state["initial_populations"]["train-1"]["objectives_dtype"] = "<f4"
    with pytest.raises(ValueError, match="objectives dtype"):
        decode_state(
            state, EvaluationContext("run", ("train-1",), "moead", 7, "budget-v1")
        )
    restored_evaluator = HistoricalPermutationEvaluator(
        {"train-1": problem},
        EvaluationContext("run", ("train-1",), "moead", 7, "budget-v1"),
        lambda *_: pytest.fail("restored candidates must not be reevaluated"),
    )
    restored_evaluator.restore_state(json.loads(json.dumps(evaluator.snapshot_state())))
    assert (
        restored_evaluator.initial_populations["train-1"].content_sha256
        == resolved.content_sha256
    )
    assert (
        restored_evaluator.initial_populations["train-1"].population.dtype == np.uint32
    )


def test_initial_population_identity_includes_dtype_and_shape():
    int_values = np.array([[0, 1]], dtype=np.int32)
    float_values = np.array([[0, 1]], dtype=np.uint32)
    same_dtype_different_shape = np.array([[0], [1]], dtype=np.int32)
    one_row = InitialPopulationSnapshot(int_values, np.zeros((1, 1)))
    different_dtype = InitialPopulationSnapshot(float_values, np.zeros((1, 1)))
    different_shape = InitialPopulationSnapshot(
        same_dtype_different_shape, np.zeros((2, 1))
    )
    assert one_row.population.tobytes() == different_dtype.population.tobytes()
    assert one_row.content_sha256 != different_dtype.content_sha256
    assert one_row.content_sha256 != different_shape.content_sha256


def test_ge_rejects_incomplete_initial_population_snapshots_before_publish():
    grammar = parse_bnf("<start> ::= cx")
    candidate = Individual((0, 0), map_genome(grammar, (0, 0)), candidate_id="one")
    problems = {
        name: MQAP(
            np.array([[0, 1], [1, 0]]),
            np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
        )
        for name in ("a", "b")
    }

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
            initial_population=np.array([[0, 1]])
            if instance is problems["a"]
            else None,
            initial_objectives=np.array([[1.0, 2.0]])
            if instance is problems["a"]
            else None,
        )

    evaluator = HistoricalPermutationEvaluator(
        problems,
        EvaluationContext("run", ("a", "b"), "moead", 7, "budget-v1"),
        run_moea,
    )
    with pytest.raises(ValueError, match="initial populations are incomplete"):
        evaluator((candidate,))
    assert evaluator.evaluation_count == 0
    assert evaluator.ranking_snapshot is None
    assert evaluator.initial_populations == {}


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
            initial_population=np.array([[0, 1], [1, 0]]),
            initial_objectives=np.array([[1.0, 2.0], [2.0, 1.0]]),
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
        Path(__file__).parents[2] / "fixtures/grammars/synthetic_composition_v1.bnf"
    )
    grammar = parse_bnf(grammar_file.read_text(encoding="utf-8"))
    config = _search_config(
        population_size=2,
        genome_length=2,
        generations=2,
        mutation_probability=0.0,
        variation_profile="modern",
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
            initial_population=np.array([[0, 1]]),
            initial_objectives=np.array([[1.0, 2.0]]),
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
        lambda *_: MoeaResult(
            front,
            solutions,
            1,
            1,
            1,
            1,
            1,
            7,
            "completed",
            initial_population=np.array([[0, 1]]),
            initial_objectives=np.array([[1.0, 2.0]]),
        ),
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

    assert state["schema"] == "ge-historical-evaluator-with-ranking-indicator-v1"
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
                initial_population=np.array([[0, 1]]),
                initial_objectives=np.array([[1.0, 2.0]]),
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


def test_riesz_indicator_is_persisted_and_checked_on_restore():
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    context = EvaluationContext("run", ("train-1",), "moead", 7, "budget-v1")

    def runner(operator, instance, seed):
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
            initial_population=np.array([[0, 1]]),
            initial_objectives=np.array([[1.0, 2.0]]),
        )

    runner._config = SimpleNamespace(
        name="test-runner", parameters={"ranking_indicator": "riesz"}
    )
    runner._population_plan = object()
    candidate = Individual((0, 0), map_genome(parse_bnf("<start> ::= cx"), (0, 0)))
    source = HistoricalPermutationEvaluator({"train-1": problem}, context, runner)
    source((candidate,))
    state = source.snapshot_state()

    assert state["ranking_indicator"] == "riesz"
    target = HistoricalPermutationEvaluator({"train-1": problem}, context, runner)
    target.restore_state(state)
    assert target.ranking_snapshot is not None
    assert target.ranking_snapshot.indicator == "riesz"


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
            initial_population=np.array([[0, 1]]),
            initial_objectives=np.array([[1.0, 2.0]]),
        )

    evaluator = HistoricalPermutationEvaluator(
        {"train-1": problem},
        EvaluationContext("run", ("train-1",), "moead", 7, "budget-v1"),
        run_moea,
    )
    evaluator((candidate,))
    return evaluator
