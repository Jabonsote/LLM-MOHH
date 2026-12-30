"""Tests for the provider-independent LLaMEA search core."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.adapters.pymoo_problem import PymooProblem
from mohh.configuration.models import ComponentConfig
from mohh.evaluation import (
    EvaluationContext,
    EvaluationSubject,
    InitialPopulationCohort,
    InitialPopulationPlan,
)
from mohh.experiments import build_configured_moea_runner
from mohh.infrastructure import SandboxUnavailable, validate_source
from mohh.infrastructure.checkpoints import (
    CheckpointIdentity,
    load_llamea_checkpoint,
    save_llamea_checkpoint,
)
from mohh.infrastructure.checkpoints.codec import digest, encode, json_value
from mohh.infrastructure.llm import MockProvider, ReplayProvider
from mohh.infrastructure.llm_contracts import LlmRequest, LlmResponse
from mohh.moea.contracts import MoeaResult
from mohh.moea.moead import MoeadAdapter, MoeadConfig
from mohh.moea.mutation import NoMutation
from mohh.operators.permutation import cycle_pair, ordered_pair
from mohh.problems.mqap import MQAP
from mohh.ranking import rank_cohort
from mohh.search.llamea import (
    LLaMEAConfig,
    LLaMEAEvaluationError,
    permutation_cohort_evaluator,
    run_llamea,
)
from mohh.search.llamea.errors import InvalidProposalError, classify_operator_failure
from mohh.search.llamea.feedback import FeedbackArtifact
from mohh.search.llamea.provider import LlmProposalGenerator


def _candidate_scores(cohort):
    return tuple(float(item.candidate) for item in cohort)


@pytest.mark.parametrize(
    ("previous", "proposal", "threshold", "expected"),
    (
        ("def crossover(a, b): return a", "def crossover(a, b): return a", 1.0, True),
        (
            "def crossover(a, b): return a + b",
            "def crossover(a, b): return a + c",
            0.8,
            True,
        ),
        (
            "def crossover(a, b): return a + b",
            "def crossover(x, y): return sorted(y)",
            0.8,
            False,
        ),
    ),
)
def test_novelty_threshold_checks_source_similarity(
    previous, proposal, threshold, expected
):
    from mohh.search.llamea.loop import _repeated_source

    state = SimpleNamespace(proposals=(SimpleNamespace(source=previous),))
    candidate = SimpleNamespace(source=proposal)

    assert _repeated_source(state, candidate, threshold) is expected


@pytest.mark.parametrize("budget, retries", [(1, 1), (None, 5)])
def test_novelty_failure_uses_generation_retry_budget(budget, retries):
    calls = 0
    initial = SimpleNamespace(source="initial", score=2.0)
    duplicate = SimpleNamespace(source="initial", score=1.0)
    replacement = SimpleNamespace(source="new", score=1.0)

    def generate(_candidate, _iteration):
        nonlocal calls
        calls += 1
        return duplicate if calls <= retries else replacement

    def evaluate(cohort):
        return tuple(item.candidate.score for item in cohort)

    result = run_llamea(
        initial,
        LLaMEAConfig(iterations=1, generation_retries=budget, novelty_threshold=1.0),
        generate=generate,
        evaluate_cohort=evaluate,
        candidate_fingerprint=lambda candidate: candidate.source,
    )

    assert calls == retries + 1
    assert result.incumbent is replacement


def test_best_iteration_tracks_last_accepted_incumbent_including_equal_acceptance():
    proposals = iter((1.0, 1.0))
    result = run_llamea(
        2.0,
        LLaMEAConfig(iterations=2, accept_equal=True),
        generate=lambda *_: next(proposals),
        evaluate_cohort=lambda cohort: tuple(float(item.candidate) for item in cohort),
        candidate_fingerprint=repr,
    )

    assert result.incumbent_id == "llamea:proposal:2"
    assert result.checkpoint_state is not None
    assert result.checkpoint_state.best_score == 1.0
    assert result.checkpoint_state.best_iteration == 2


def test_patience_tracks_last_accepted_local_cohort_not_minimum_across_cohorts():
    # Scores are local cohort ranks and may rise after a valid acceptance.
    cohorts = iter(((10.0, 1.0), (5.0, 4.0), (8.0, 7.0), (9.0, 6.0)))
    generated = iter((1.0, 2.0, 3.0, 4.0))

    result_ready = [False]

    def evaluate(cohort):
        if len(cohort) == 1 and not result_ready[0]:
            result_ready[0] = True
            return (10.0,)
        return next(cohorts)

    result = run_llamea(
        10.0,
        LLaMEAConfig(iterations=4, patience=1),
        generate=lambda *_: next(generated),
        evaluate_cohort=evaluate,
        candidate_fingerprint=repr,
    )

    assert result.iterations == 4
    assert result.accepted == (True, True, True, True)
    assert result.checkpoint_state is not None
    assert result.checkpoint_state.best_score == 6.0
    assert result.checkpoint_state.best_iteration == 4


def test_resume_rebuilds_patience_boundary_from_accepted_trace():
    first = run_llamea(
        10.0,
        LLaMEAConfig(iterations=3),
        generate=lambda *_: 5.0,
        evaluate_cohort=lambda cohort: tuple(float(item.candidate) for item in cohort),
        candidate_fingerprint=repr,
        max_new_iterations=1,
    )
    stale_state = replace(
        first.checkpoint_state,
        best_score=1.0,
        best_iteration=0,
    )

    resumed = run_llamea(
        10.0,
        LLaMEAConfig(iterations=3, patience=1),
        generate=lambda *_: 4.0,
        evaluate_cohort=lambda cohort: tuple(float(item.candidate) for item in cohort),
        candidate_fingerprint=repr,
        resume_state=stale_state,
        max_new_iterations=1,
    )

    assert resumed.iterations == 2
    assert resumed.accepted == (True, True)
    assert resumed.checkpoint_state is not None
    assert resumed.checkpoint_state.best_score == 4.0
    assert resumed.checkpoint_state.best_iteration == 2


def test_sandbox_infrastructure_failures_retry_same_proposal_then_abort():
    from mohh.infrastructure.sandbox import SandboxUnavailable

    calls = 0
    checkpoints = []

    def evaluate(cohort):
        nonlocal calls
        if len(cohort) == 1:
            return (4.0,)
        calls += 1
        raise SandboxUnavailable("isolation worker unavailable")

    with pytest.raises(LLaMEAEvaluationError) as captured:
        run_llamea(
            4.0,
            LLaMEAConfig(iterations=3, generation_retries=1, evaluation_retries=1),
            generate=lambda *_: 3.0,
            evaluate_cohort=evaluate,
            candidate_fingerprint=repr,
            checkpoint_observer=checkpoints.append,
        )

    assert captured.value.cause_type == "SandboxUnavailable"
    assert calls == 2  # initial attempt plus one configured retry
    assert checkpoints[-1].completed_iterations == 0
    assert checkpoints[-1].proposals == ()


def test_sandbox_timeout_is_recorded_and_search_continues_with_next_proposal():
    calls = 0
    proposals = iter((3.0, 2.0, 1.0))

    def generate(*_):
        return next(proposals)

    def evaluate(cohort):
        nonlocal calls
        if len(cohort) == 1:
            return (4.0,)
        calls += 1
        if calls < 3:
            raise LLaMEAEvaluationError(
                tuple(item.candidate_id for item in cohort),
                "SandboxTimeout",
                retryable=True,
            )
        return (4.0, 2.0)

    result = run_llamea(
        4.0,
        LLaMEAConfig(iterations=1, generation_retries=1, evaluation_retries=1),
        generate=generate,
        evaluate_cohort=evaluate,
        candidate_fingerprint=repr,
    )

    assert result.iterations == 1
    assert result.proposals == (1.0,)
    assert result.accepted == (True,)
    assert calls == 3
    assert result.generation_failures[0].stage == "validation"
    assert result.generation_failures[0].cause_type == "SandboxTimeout"


def test_distributed_sandbox_timeout_is_classified_as_retryable_timeout():
    assert (
        classify_operator_failure(
            RuntimeError(
                "WorkerFailure: SandboxUnavailable: isolated execution timed out"
            )
        )
        == "SandboxTimeout"
    )


def test_distributed_sandbox_valueerror_is_classified_as_operator_failure():
    assert (
        classify_operator_failure(
            RuntimeError("ValueError: sandbox crossover result is not a literal")
        )
        == "SandboxedOperatorError"
    )


def test_invalid_sandbox_permutation_retries_the_proposal():
    calls = 0

    def evaluate(cohort):
        nonlocal calls
        if len(cohort) == 1:
            return (4.0,)
        calls += 1
        if calls == 1:
            raise ValueError("sandbox crossover must return two valid permutations")
        return (4.0, 3.0)

    result = run_llamea(
        4.0,
        LLaMEAConfig(iterations=1, generation_retries=1),
        generate=lambda *_: 3.0,
        evaluate_cohort=evaluate,
        candidate_fingerprint=repr,
    )

    assert result.iterations == 1
    assert result.proposals == (3.0,)
    assert calls == 2


class _SnapshotScorer:
    def __init__(self):
        self.ranking_snapshot = None

    def __call__(self, cohort):
        fronts = {
            item.candidate_id: [
                [
                    float(item.candidate)
                    if isinstance(item.candidate, (int, float))
                    else float(index),
                    float(item.candidate)
                    if isinstance(item.candidate, (int, float))
                    else float(index),
                ]
            ]
            for index, item in enumerate(cohort)
        }
        self.ranking_snapshot = rank_cohort(fronts)
        return tuple(
            float(item.candidate)
            if isinstance(item.candidate, (int, float))
            else self.ranking_snapshot.fitness[item.candidate_id]
            for item in cohort
        )


def test_llamea_permutation_factory_uses_injected_parser_and_cohort():
    context = EvaluationContext("ctx", ("instance",), "moead", 1, "budget")
    instances = {"instance": SimpleNamespace(n_var=2, n_obj=2)}

    def run(operator, _problem, seed):
        value = 0.0 if operator is cycle_pair else 1.0
        return MoeaResult(
            front=np.array([[value, value]]),
            solutions=np.array([[0, 1]]),
            evaluations=1,
            generations=1,
            requested_generations=1,
            completed_generations=1,
            population_size=1,
            seed=seed,
            initial_population=np.array([[0, 1]], dtype=np.int64),
            initial_objectives=np.array([[1.0, 1.0]]),
            status="completed",
        )

    scorer = permutation_cohort_evaluator(
        lambda candidate: candidate,
        instances,
        context,
        run,
    )
    scores = scorer(
        (
            EvaluationSubject("cx", cycle_pair, "cx-v1"),
            EvaluationSubject("ox", ordered_pair, "ox-v1"),
        )
    )
    assert len(scores) == 2
    assert all(np.isfinite(scores))


def test_llamea_uses_plan_and_rejects_resume_with_different_plan():
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    decisions = np.array([[0, 1], [1, 0]], dtype=np.int64)
    instance_hash = problem.content_sha256

    def make_plan(population):
        cohort = InitialPopulationCohort("instance", instance_hash, population)
        return InitialPopulationPlan(
            "train",
            0,
            "paired-design",
            "fixed",
            "fixed-v1",
            42,
            {"instance": cohort},
        )

    plan = make_plan(decisions)
    context = EvaluationContext("planned", ("instance",), "moead", 42, "budget")
    runner = build_configured_moea_runner(
        ComponentConfig("moead", {"partitions": 1, "neighbors": 2, "generations": 1}),
        population_plan=plan,
        search_split="train",
        experiment_seed=42,
        repetition=0,
    )
    evaluator = permutation_cohort_evaluator(
        lambda candidate: candidate,
        {"instance": problem},
        context,
        runner,
    )
    scores = evaluator(
        (
            EvaluationSubject("cx", cycle_pair, "cycle-v1"),
            EvaluationSubject("ox", ordered_pair, "ordered-v1"),
        )
    )
    state = evaluator.snapshot_state()
    assert state["population_plan_id"] == plan.plan_id
    np.testing.assert_array_equal(
        evaluator.initial_populations["instance"].population,
        plan.cohorts["instance"].decisions,
    )

    changed_plan = make_plan(np.array([[1, 0], [0, 1]], dtype=np.int64))
    changed_runner = build_configured_moea_runner(
        ComponentConfig("moead", {"partitions": 1, "neighbors": 2, "generations": 1}),
        population_plan=changed_plan,
        search_split="train",
        experiment_seed=42,
        repetition=0,
    )
    resumed = permutation_cohort_evaluator(
        lambda candidate: candidate,
        {"instance": problem},
        context,
        changed_runner,
    )
    with pytest.raises(ValueError, match="plan does not match"):
        resumed.restore_state(state)
    with pytest.raises(ValueError, match="plan does not match"):
        resumed.validate_search_checkpoint(
            state,
            {"cx": "cycle-v1", "ox": "ordered-v1"},
            ("cx", "ox"),
            "cx",
            scores[0],
        )


def test_llamea_reuses_parent_and_keeps_rejected_front_in_historical_ranks():
    context = EvaluationContext("history", ("instance",), "moead", 9, "budget")
    problem = SimpleNamespace(n_var=2, n_obj=2)
    operators = {name: (lambda: name) for name in ("parent", "reject", "accept")}
    fronts = iter(([[1.0, 8.0]], [[8.0, 1.0]], [[2.0, 2.0]]))
    calls = []

    def run(operator, _problem, seed):
        calls.append(operator)
        return MoeaResult(
            front=np.asarray(next(fronts)),
            solutions=np.array([[0, 1]]),
            evaluations=1,
            generations=1,
            requested_generations=1,
            completed_generations=1,
            population_size=1,
            seed=seed,
            initial_population=np.array([[0, 1]], dtype=np.int64),
            initial_objectives=np.array([[1.0, 1.0]]),
            status="completed",
        )

    scorer = permutation_cohort_evaluator(
        operators.__getitem__, {"instance": problem}, context, run
    )
    proposals = iter(("reject", "accept"))
    result = run_llamea(
        "parent",
        LLaMEAConfig(iterations=2),
        generate=lambda _candidate, _iteration: next(proposals),
        evaluate_cohort=scorer,
        candidate_fingerprint=lambda candidate: repr(candidate),
    )

    assert result.accepted == (False, True)
    assert result.incumbent_id == "llamea:proposal:2"
    assert len(calls) == 3

    snapshot = scorer.ranking_snapshot
    assert snapshot is not None
    assert snapshot.candidate_ids == (
        "llamea:initial",
        "llamea:proposal:2",
    )
    assert "llamea:proposal:1" not in snapshot.instance_ranks["instance"]
    assert snapshot.instance_nadirs["instance"].tolist() == [2.0, 8.0]

    restored = permutation_cohort_evaluator(
        operators.__getitem__, {"instance": problem}, context, run
    )
    restored.restore_state(scorer.snapshot_state())
    restored_scores = restored(
        (
            EvaluationSubject("llamea:initial", "parent", "'parent'"),
            EvaluationSubject("llamea:proposal:2", "accept", "'accept'"),
        )
    )
    assert tuple(restored_scores) == tuple(
        snapshot.fitness[candidate]
        for candidate in ("llamea:initial", "llamea:proposal:2")
    )
    assert len(calls) == 3
    assert restored.ranking_snapshot is not None
    assert restored.ranking_snapshot.candidate_ids == snapshot.candidate_ids


def _parallel_cohort_setup():
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    context = EvaluationContext("parallel", ("synthetic",), "moead", 11, "g1")
    config = ComponentConfig(
        "moead", {"partitions": 1, "neighbors": 2, "generations": 2}
    )
    cohort = (
        EvaluationSubject("cx", cycle_pair, "cycle-v1"),
        EvaluationSubject("ox", ordered_pair, "ordered-v1"),
        EvaluationSubject("pmx", ordered_pair, "ordered-v2"),
    )

    def build(workers):
        runner = build_configured_moea_runner(config)
        return permutation_cohort_evaluator(
            lambda candidate: candidate,
            {"synthetic": problem},
            context,
            runner,
            workers,
        )

    return build, cohort


def _parallel_evidence(evaluator):
    snapshot = evaluator.ranking_snapshot
    assert snapshot is not None
    return (
        snapshot.candidate_ids,
        dict(snapshot.fitness),
        dict(snapshot.instance_ranks["synthetic"]),
        evaluator.snapshot_state(),
        {
            instance: (value.population.tobytes(), value.content_sha256)
            for instance, value in evaluator.initial_populations.items()
        },
    )


def _record_parallel_calls(monkeypatch):
    from mohh.core import _worker_pool
    from mohh.search.llamea import evaluation as evaluation_module

    calls = []
    original = evaluation_module.parallel_map

    def recording_parallel_map(function, tasks, **kwargs):
        calls.append(kwargs.get("threads"))
        return original(function, tasks, **kwargs)

    monkeypatch.setattr(_worker_pool, "available_workers", lambda: 8)
    monkeypatch.setattr(evaluation_module, "parallel_map", recording_parallel_map)
    return calls


def test_llamea_cohort_process_workers_match_single_worker(monkeypatch):
    calls = _record_parallel_calls(monkeypatch)
    build, cohort = _parallel_cohort_setup()
    single = build(1)
    expected = single(cohort)
    assert calls == [True]
    calls.clear()
    parallel = build(4)
    observed = parallel(cohort)

    assert observed == expected
    assert _parallel_evidence(parallel) == _parallel_evidence(single)
    assert parallel.objective_evaluations == single.objective_evaluations
    assert calls == [False]


def test_llamea_cohort_falls_back_to_threads_for_unreconstructible_runner(
    monkeypatch,
):
    calls = _record_parallel_calls(monkeypatch)

    def run(operator, _problem, seed):
        return MoeaResult(
            front=np.array([[1.0, 2.0]]),
            solutions=np.array([[0, 1]]),
            evaluations=1,
            generations=1,
            requested_generations=1,
            completed_generations=1,
            population_size=1,
            seed=seed,
            initial_population=np.array([[0, 1]], dtype=np.int64),
            initial_objectives=np.array([[1.0, 2.0]]),
            status="completed",
        )

    context = EvaluationContext("threads", ("instance",), "moead", 2, "budget")
    evaluator = permutation_cohort_evaluator(
        lambda candidate: candidate,
        {"instance": SimpleNamespace(n_var=2, n_obj=2)},
        context,
        run,
        workers=4,
    )
    scores = evaluator(
        (
            EvaluationSubject("first", cycle_pair, "first-v1"),
            EvaluationSubject("second", ordered_pair, "second-v1"),
        )
    )

    assert all(np.isfinite(scores))
    assert calls == [True]


def test_llamea_evaluator_rejects_reused_identity_with_changed_content():
    context = EvaluationContext("identity", ("instance",), "moead", 2, "budget")
    problem = SimpleNamespace(n_var=2, n_obj=2)
    calls = []

    def run(_operator, _problem, seed):
        calls.append(seed)
        return MoeaResult(
            front=np.array([[1.0, 1.0]]),
            solutions=np.array([[0, 1]]),
            evaluations=1,
            generations=1,
            requested_generations=1,
            completed_generations=1,
            population_size=1,
            seed=seed,
            initial_population=np.array([[0, 1]], dtype=np.int64),
            initial_objectives=np.array([[1.0, 1.0]]),
            status="completed",
        )

    evaluator = permutation_cohort_evaluator(
        lambda candidate: candidate,
        {"instance": problem},
        context,
        run,
    )
    evaluator((EvaluationSubject("same-id", cycle_pair, "cycle-v1"),))
    with pytest.raises(ValueError, match="reused for different content"):
        evaluator((EvaluationSubject("same-id", ordered_pair, "order-v1"),))
    assert len(calls) == 1


def test_llamea_evaluator_restores_empty_checkpoint_state():
    context = EvaluationContext("empty", ("instance",), "moead", 2, "budget")
    problem = SimpleNamespace(n_var=2, n_obj=2)
    scorer = permutation_cohort_evaluator(
        lambda candidate: candidate,
        {"instance": problem},
        context,
        lambda *_: None,
    )
    restored = permutation_cohort_evaluator(
        lambda candidate: candidate,
        {"instance": problem},
        context,
        lambda *_: None,
    )
    restored.restore_state(scorer.snapshot_state())
    assert restored.ranking_snapshot is None
    assert restored.snapshot_state() == scorer.snapshot_state()


def test_llamea_evaluator_failed_restore_does_not_change_live_state():
    context = EvaluationContext("atomic", ("instance",), "moead", 2, "budget")
    problem = SimpleNamespace(n_var=2, n_obj=2)

    def run(_operator, _problem, seed):
        return MoeaResult(
            front=np.array([[1.0, 1.0]]),
            solutions=np.array([[0, 1]]),
            evaluations=1,
            generations=1,
            requested_generations=1,
            completed_generations=1,
            population_size=1,
            seed=seed,
            initial_population=np.array([[0, 1]], dtype=np.int64),
            initial_objectives=np.array([[1.0, 1.0]]),
            status="completed",
        )

    scorer = permutation_cohort_evaluator(
        lambda candidate: candidate,
        {"instance": problem},
        context,
        run,
    )
    subject = EvaluationSubject("candidate", cycle_pair, "cycle-v1")
    scorer((subject,))
    before = scorer.snapshot_state()
    invalid = dict(before)
    invalid["candidate_fingerprints"] = {"unknown": "fingerprint"}
    with pytest.raises(ValueError, match="identities are inconsistent"):
        scorer.restore_state(invalid)
    assert scorer.snapshot_state() == before


def test_llamea_evaluator_retains_initial_population_evidence_in_checkpoint():
    context = EvaluationContext("snapshot", ("instance",), "moead", 4, "budget")
    problem = SimpleNamespace(n_var=2, n_obj=2)

    def run(_operator, _problem, seed):
        return MoeaResult(
            front=np.array([[1.0, 1.0]]),
            solutions=np.array([[0, 1]]),
            evaluations=1,
            generations=1,
            requested_generations=1,
            completed_generations=1,
            population_size=1,
            seed=seed,
            initial_population=np.array([[0, 1]], dtype=np.int64),
            initial_objectives=np.array([[1.0, 1.0]]),
            status="completed",
        )

    evaluator = permutation_cohort_evaluator(
        lambda candidate: candidate, {"instance": problem}, context, run
    )
    evaluator((EvaluationSubject("candidate", cycle_pair, "cycle-v1"),))
    expected = evaluator.initial_populations["instance"].content_sha256
    state = evaluator.snapshot_state()

    restored = permutation_cohort_evaluator(
        lambda candidate: candidate, {"instance": problem}, context, run
    )
    restored.restore_state(state)
    assert restored.initial_populations["instance"].content_sha256 == expected
    assert restored.initial_populations["instance"].population.dtype == np.int64
    assert restored.snapshot_state() == state


def test_llamea_evaluator_rejects_mismatched_cohort_initial_populations_atomically():
    context = EvaluationContext("mismatch", ("instance",), "moead", 4, "budget")
    problem = SimpleNamespace(n_var=2, n_obj=2)
    calls = 0

    def run(operator, _problem, seed):
        nonlocal calls
        calls += 1
        return MoeaResult(
            front=np.array([[float(calls), 1.0]]),
            solutions=np.array([[0, 1]]),
            evaluations=1,
            generations=1,
            requested_generations=1,
            completed_generations=1,
            population_size=1,
            seed=seed,
            initial_population=np.array(
                [[0, 1] if operator is cycle_pair else [1, 0]], dtype=np.int64
            ),
            initial_objectives=np.array([[1.0, 1.0]]),
            status="completed",
        )

    evaluator = permutation_cohort_evaluator(
        lambda candidate: candidate, {"instance": problem}, context, run
    )
    before = evaluator.snapshot_state()
    with pytest.raises(ValueError, match="disagree on initial population"):
        evaluator(
            (
                EvaluationSubject("first", cycle_pair, "first-v1"),
                EvaluationSubject("second", ordered_pair, "second-v1"),
            )
        )
    assert evaluator.snapshot_state() == before
    assert evaluator.ranking_snapshot is None
    assert evaluator.initial_populations == {}


def test_llamea_evaluator_restores_legacy_checkpoint_as_unavailable_evidence():
    context = EvaluationContext("legacy", ("instance",), "moead", 4, "budget")
    problem = SimpleNamespace(n_var=2, n_obj=2)

    def run(_operator, _problem, seed):
        return MoeaResult(
            front=np.array([[1.0, 1.0]]),
            solutions=np.array([[0, 1]]),
            evaluations=1,
            generations=1,
            requested_generations=1,
            completed_generations=1,
            population_size=1,
            seed=seed,
            initial_population=np.array([[0, 1]], dtype=np.int64),
            initial_objectives=np.array([[1.0, 1.0]]),
            status="completed",
        )

    evaluator = permutation_cohort_evaluator(
        lambda candidate: candidate, {"instance": problem}, context, run
    )
    evaluator((EvaluationSubject("candidate", cycle_pair, "cycle-v1"),))
    legacy = evaluator.snapshot_state()
    legacy["schema"] = "historical-ranking-ledger-5"
    legacy.pop("initial_populations")
    legacy.pop("legacy_initial_population_evidence_unavailable")

    resumed = permutation_cohort_evaluator(
        lambda candidate: candidate, {"instance": problem}, context, run
    )
    resumed.restore_state(legacy)
    migrated = resumed.snapshot_state()
    assert migrated["schema"] == "historical-ranking-ledger-7"
    assert migrated["legacy_initial_population_evidence_unavailable"] is True
    assert migrated["initial_populations"] == {}


def test_llamea_evaluator_rejects_missing_initial_population_without_publishing():
    context = EvaluationContext("missing", ("instance",), "moead", 4, "budget")
    problem = SimpleNamespace(n_var=2, n_obj=2)

    def run(_operator, _problem, seed):
        return MoeaResult(
            front=np.array([[1.0, 1.0]]),
            solutions=np.array([[0, 1]]),
            evaluations=1,
            generations=1,
            requested_generations=1,
            completed_generations=1,
            population_size=1,
            seed=seed,
            status="completed",
        )

    evaluator = permutation_cohort_evaluator(
        lambda candidate: candidate, {"instance": problem}, context, run
    )
    before = evaluator.snapshot_state()
    with pytest.raises(ValueError, match="initial populations are incomplete"):
        evaluator((EvaluationSubject("candidate", cycle_pair, "cycle-v1"),))
    assert evaluator.snapshot_state() == before
    assert evaluator.ranking_snapshot is None


def test_llamea_evaluator_rejects_corrupt_initial_population_checkpoint_atomically():
    context = EvaluationContext("corrupt", ("instance",), "moead", 4, "budget")
    problem = SimpleNamespace(n_var=2, n_obj=2)

    def run(_operator, _problem, seed):
        return MoeaResult(
            front=np.array([[1.0, 1.0]]),
            solutions=np.array([[0, 1]]),
            evaluations=1,
            generations=1,
            requested_generations=1,
            completed_generations=1,
            population_size=1,
            seed=seed,
            initial_population=np.array([[0, 1]], dtype=np.int64),
            initial_objectives=np.array([[1.0, 1.0]]),
            status="completed",
        )

    evaluator = permutation_cohort_evaluator(
        lambda candidate: candidate, {"instance": problem}, context, run
    )
    evaluator((EvaluationSubject("candidate", cycle_pair, "cycle-v1"),))
    before = evaluator.snapshot_state()
    corrupted = dict(before)
    snapshots = dict(before["initial_populations"])
    snapshot = dict(snapshots["instance"])
    snapshot["content_sha256"] = "0" * 64
    snapshots["instance"] = snapshot
    corrupted["initial_populations"] = snapshots

    with pytest.raises(ValueError, match="content identity does not match"):
        evaluator.restore_state(corrupted)
    assert evaluator.snapshot_state() == before


def test_llamea_checkpoint_resume_matches_continuous_cohort_search(tmp_path):
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    context = EvaluationContext("resume", ("instance",), "moead", 5, "small")
    operators = {"cx": cycle_pair, "pmx": ordered_pair, "ox": lambda x, y, rng: x}
    fronts = {"cx": [[1.0, 4.0]], "pmx": [[2.0, 3.0]], "ox": [[3.0, 2.0]]}
    config = LLaMEAConfig(iterations=2)

    def evaluator():
        def run(operator, _problem, seed):
            name = next(key for key, value in operators.items() if value is operator)
            return MoeaResult(
                front=np.asarray(fronts[name]),
                solutions=np.array([[0, 1]]),
                evaluations=1,
                generations=1,
                requested_generations=1,
                completed_generations=1,
                population_size=1,
                seed=seed,
                initial_population=np.array([[0, 1]], dtype=np.int64),
                initial_objectives=np.array([[1.0, 1.0]]),
                status="completed",
            )

        return permutation_cohort_evaluator(
            operators.__getitem__, {"instance": problem}, context, run
        )

    def generate(_candidate, iteration):
        return ("pmx", "ox")[iteration]

    def fingerprint(candidate):
        return f"operator:{candidate}"

    continuous_evaluator = evaluator()
    continuous = run_llamea(
        "cx",
        config,
        generate=generate,
        evaluate_cohort=continuous_evaluator,
        candidate_fingerprint=fingerprint,
    )

    partial_evaluator = evaluator()
    partial = run_llamea(
        "cx",
        config,
        generate=generate,
        evaluate_cohort=partial_evaluator,
        candidate_fingerprint=fingerprint,
        max_new_iterations=1,
    )
    assert not partial.budget_complete
    identity = CheckpointIdentity("llamea-resume", "llamea-protocol-1")
    checkpoint = tmp_path / "llamea.json"
    assert partial.checkpoint_state is not None
    save_llamea_checkpoint(
        checkpoint,
        identity=identity,
        state=partial.checkpoint_state,
        encode_candidate=str,
    )
    _, restored_state = load_llamea_checkpoint(
        checkpoint,
        expected_identity=identity,
        decode_candidate=str,
    )
    resumed_evaluator = evaluator()
    resumed = run_llamea(
        "cx",
        config,
        generate=generate,
        evaluate_cohort=resumed_evaluator,
        candidate_fingerprint=fingerprint,
        resume_state=restored_state,
    )

    assert resumed == continuous
    assert resumed.budget_complete
    assert partial_evaluator.objective_evaluations == 2
    assert resumed_evaluator.objective_evaluations == 3

    from mohh.infrastructure.checkpoints.llamea_codec_encode import encode_state_payload
    from mohh.infrastructure.checkpoints.llamea_delta import (
        CheckpointSeries,
        read_series,
    )

    series = CheckpointSeries()
    for index, state in enumerate((partial.checkpoint_state, resumed.checkpoint_state)):
        path = tmp_path / f"checkpoint-{index:06d}.json"
        path.write_bytes(series.boundary({}, state, str, final=False))
        assert read_series(path)["state"] == encode_state_payload(state, str)
    assert read_series(path)["state"]["evaluator_state"] == json.loads(
        json.dumps(resumed_evaluator.snapshot_state())
    )
    assert continuous_evaluator.objective_evaluations == 3

    with pytest.raises(ValueError, match="identity does not match"):
        load_llamea_checkpoint(
            checkpoint,
            expected_identity=CheckpointIdentity("other-run", "llamea-protocol-1"),
            decode_candidate=str,
        )
    document = json.loads(checkpoint.read_text(encoding="utf-8"))
    document["state"]["unexpected"] = True
    unsigned = {
        key: value for key, value in document.items() if key != "checkpoint_sha256"
    }
    document["checkpoint_sha256"] = digest(encode(unsigned))
    invalid = tmp_path / "invalid.json"
    invalid.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid structure"):
        load_llamea_checkpoint(
            invalid,
            expected_identity=identity,
            decode_candidate=str,
        )


def test_llamea_resume_restores_callable_object_state():
    class Generator:
        def __init__(self):
            self.calls = 0

        def __call__(self, candidate, _iteration):
            self.calls += 1
            return candidate - 1

        def snapshot_state(self):
            return {"calls": self.calls}

        def restore_state(self, state):
            self.calls = state["calls"]

    config = LLaMEAConfig(iterations=2)
    continuous = run_llamea(
        5,
        config,
        generate=Generator(),
        evaluate_cohort=_candidate_scores,
        candidate_fingerprint=repr,
    )
    partial = run_llamea(
        5,
        config,
        generate=Generator(),
        evaluate_cohort=_candidate_scores,
        candidate_fingerprint=repr,
        max_new_iterations=1,
    )
    resumed_generator = Generator()
    resumed = run_llamea(
        5,
        config,
        generate=resumed_generator,
        evaluate_cohort=_candidate_scores,
        candidate_fingerprint=repr,
        resume_state=partial.checkpoint_state,
        max_new_iterations=5,
    )
    assert resumed == continuous
    assert resumed_generator.calls == 2


def test_llamea_strategy_seed_and_trace_resume_deterministically(tmp_path):
    config = LLaMEAConfig(iterations=50, exploration_decay=1.0)

    def run(seed, *, limit=None, resume_state=None):
        contexts = []

        def generate_with_context(candidate, _iteration, _feedback, context):
            contexts.append(context)
            return candidate + 1

        result = run_llamea(
            0,
            config,
            generate=lambda candidate, _iteration: candidate + 1,
            generate_with_context=generate_with_context,
            strategy_seed=seed,
            evaluate_cohort=_candidate_scores,
            candidate_fingerprint=repr,
            max_new_iterations=limit,
            resume_state=resume_state,
        )
        return result, contexts

    continuous, expected_contexts = run(31)
    partial, initial_contexts = run(31, limit=25)
    assert initial_contexts == expected_contexts[:25]
    assert partial.checkpoint_state is not None
    assert partial.checkpoint_state.proposal_strategy_seed == 31
    identity = CheckpointIdentity("strategy-resume", "llamea-protocol-1")
    checkpoint = tmp_path / "strategy.json"
    save_llamea_checkpoint(
        checkpoint,
        identity=identity,
        state=partial.checkpoint_state,
        encode_candidate=lambda value: value,
    )
    _, restored_state = load_llamea_checkpoint(
        checkpoint,
        expected_identity=identity,
        decode_candidate=lambda value: value,
    )

    resumed, resumed_contexts = run(
        31,
        limit=25,
        resume_state=restored_state,
    )
    assert resumed == continuous
    assert resumed_contexts == expected_contexts[25:]
    with pytest.raises(ValueError, match="strategy seed does not match"):
        run(32, resume_state=restored_state, limit=2)


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_llamea_rejects_invalid_resume_iteration_limit(limit):
    with pytest.raises(ValueError, match="positive integer"):
        run_llamea(
            1,
            LLaMEAConfig(iterations=1),
            generate=lambda candidate, _iteration: candidate,
            evaluate_cohort=_candidate_scores,
            candidate_fingerprint=repr,
            max_new_iterations=limit,
        )


def test_checkpoint_json_codec_rejects_non_string_keys_and_key_collisions():
    with pytest.raises(TypeError, match="keys must be strings"):
        json_value({1: "integer", "1": "text"})


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"target_iterations": 0}, "target must be positive"),
        ({"accept_equal": 1}, "policy must be boolean"),
        ({"completed_iterations": 2}, "outside its budget"),
        ({"candidate_fingerprints": ["a", "b"]}, "immutable tuples"),
        ({"initial_fingerprint": ""}, "initial fingerprint is required"),
        ({"incumbent_id": ""}, "incumbent identity is required"),
        ({"candidate_fingerprints": ("x", "b")}, "inconsistent"),
        (
            {"initial_fingerprint": "a", "candidate_fingerprints": ("a", "")},
            "must be nonempty",
        ),
        ({"scores": (1.0,)}, "scores are incomplete"),
        ({"scores": (float("nan"), 1.0)}, "scores must be finite"),
        ({"incumbent_score": float("inf")}, "incumbent score must be finite"),
        ({"incumbent_score": 3.0}, "score is inconsistent"),
        ({"accepted": ()}, "acceptance trace is incomplete"),
        (
            {"accepted": (1,), "incumbent_id": "llamea:proposal:1"},
            "acceptance values must be boolean",
        ),
        ({"proposals": ()}, "proposal trace is incomplete"),
        ({"feedback": ()}, "feedback trace is incomplete"),
        ({"feedback": (None,)}, "feedback artifacts are invalid"),
        ({"evaluator_state": []}, "evaluator checkpoint must be a mapping"),
        ({"generation_state": {1: "value"}}, "keys must be strings"),
    ],
)
def test_llamea_checkpoint_state_rejects_inconsistent_fields(changes, message):
    state = run_llamea(
        2,
        LLaMEAConfig(iterations=1),
        generate=lambda candidate, _iteration: candidate,
        evaluate_cohort=_candidate_scores,
        candidate_fingerprint=repr,
    ).checkpoint_state
    assert state is not None
    with pytest.raises(ValueError, match=message):
        replace(state, **changes)


def test_llamea_candidate_uses_real_moead_through_shared_evaluator():
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    config = MoeadConfig(partitions=1, neighbors=2, generations=1)

    def run(operator, selected_problem, seed):
        return MoeadAdapter(PermutationCrossover(operator), NoMutation()).run(
            PymooProblem(selected_problem), config, seed
        )

    context = EvaluationContext("llamea-moead", ("synthetic",), "moead", 3, "g1")
    evaluator = permutation_cohort_evaluator(
        {"cx": cycle_pair, "ox": ordered_pair}.__getitem__,
        {"synthetic": problem},
        context,
        run,
    )
    result = run_llamea(
        "cx",
        LLaMEAConfig(iterations=1),
        generate=lambda _candidate, _iteration: "ox",
        evaluate_cohort=evaluator,
        candidate_fingerprint=lambda candidate: repr(candidate),
    )

    assert result.incumbent in {"cx", "ox"}
    assert evaluator.ranking_snapshot is not None
    assert evaluator.ranking_snapshot.candidate_ids == (
        "llamea:initial",
        "llamea:proposal:1",
    )


def test_mock_llm_proposal_runs_through_real_moead_and_shared_ranking():
    evaluator = _real_llamea_evaluator()
    provider = MockProvider(LlmResponse("ox", "mock"))
    generator = LlmProposalGenerator(
        provider,
        "mock",
        lambda _candidate: "propose a registered permutation operator",
        str,
        configuration_id="registered-operator-prompt-v1",
    )

    result = run_llamea(
        "cx",
        LLaMEAConfig(iterations=1),
        generate=generator,
        evaluate_cohort=evaluator,
        candidate_fingerprint=repr,
    )

    assert result.proposals == ("ox",)
    assert result.feedback[0].policy == "disabled"
    assert provider.request_records[0].request_id == "llamea-0"
    assert evaluator.ranking_snapshot is not None
    assert evaluator.ranking_snapshot.candidate_ids == (
        "llamea:initial",
        "llamea:proposal:1",
    )
    assert evaluator.objective_evaluations > 0


def _replay_llamea_setup():
    request_prompt = "generate a permutation crossover"
    requests = tuple(
        LlmRequest(request_prompt, "mock", request_id=f"search-{index}")
        for index in range(2)
    )
    responses = tuple(
        LlmResponse(
            candidate,
            "mock",
            request_id=request.request_id,
            prompt_sha256=request.prompt_sha256,
            effective_sha256=request.effective_sha256,
            parameters=request.parameters,
        )
        for request, candidate in zip(requests, ("ox", "cx"), strict=True)
    )
    return responses


def _real_llamea_evaluator():
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    operators = {"cx": cycle_pair, "ox": ordered_pair}
    config = MoeadConfig(partitions=1, neighbors=2, generations=1)

    def run(operator, selected_problem, seed):
        crossover = PermutationCrossover(operator)
        return MoeadAdapter(crossover, NoMutation()).run(
            PymooProblem(selected_problem), config, seed
        )

    context = EvaluationContext("llamea-replay-moead", ("synthetic",), "moead", 7, "g1")
    return permutation_cohort_evaluator(
        operators.__getitem__, {"synthetic": problem}, context, run
    )


def _replay_generator(responses):
    prompt = "generate a permutation crossover"
    return LlmProposalGenerator(
        ReplayProvider(responses),
        "mock",
        lambda _candidate: prompt,
        str,
        request_id_prefix="search",
        configuration_id="llamea-test-prompt-v1",
    )


def test_llamea_real_moead_checkpoint_restores_replay_and_ranking(tmp_path):
    responses = _replay_llamea_setup()
    config = LLaMEAConfig(iterations=2)
    evaluator = _real_llamea_evaluator()
    continuous = run_llamea(
        "cx",
        config,
        generate=_replay_generator(responses),
        evaluate_cohort=evaluator,
        candidate_fingerprint=repr,
    )
    resumed, restored_evaluator = _resume_real_llamea(responses, config, tmp_path)

    assert resumed == continuous
    assert restored_evaluator.snapshot_state() == evaluator.snapshot_state()
    assert restored_evaluator.objective_evaluations == evaluator.objective_evaluations


@pytest.mark.parametrize(
    ("corruption", "message"),
    [
        ("fingerprints", "evaluator fingerprints are inconsistent"),
        ("cohort", "evaluator cohort is inconsistent"),
        ("incumbent_score", "incumbent score is inconsistent"),
    ],
)
def test_llamea_resume_rejects_cross_inconsistent_evaluator_checkpoint(
    corruption, message
):
    config = LLaMEAConfig(iterations=2)
    partial = run_llamea(
        "cx",
        config,
        generate=lambda _candidate, _iteration: "ox",
        evaluate_cohort=_real_llamea_evaluator(),
        candidate_fingerprint=repr,
        max_new_iterations=1,
    )
    checkpoint = partial.checkpoint_state
    assert checkpoint is not None and checkpoint.evaluator_state is not None
    evaluator_state = dict(checkpoint.evaluator_state)
    if corruption == "fingerprints":
        evaluator_state["candidate_fingerprints"] = {
            **evaluator_state["candidate_fingerprints"],
            "llamea:proposal:1": "wrong-fingerprint",
        }
        changed = replace(checkpoint, evaluator_state=evaluator_state)
    elif corruption == "cohort":
        evaluator_state["active_cohort"] = ["llamea:proposal:1", "llamea:initial"]
        changed = replace(checkpoint, evaluator_state=evaluator_state)
    else:
        scores = (*checkpoint.scores[:-1], checkpoint.incumbent_score + 0.5)
        changed = replace(
            checkpoint,
            scores=scores,
            incumbent_score=scores[-1],
        )

    evaluator = _real_llamea_evaluator()
    evaluator((EvaluationSubject("keep", "cx", "keep-v1"),))
    evaluator_before = evaluator.snapshot_state()

    class Generator:
        calls = 41

        def __call__(self, _candidate, _iteration):
            self.calls += 1
            return "ox"

        def snapshot_state(self):
            return {"calls": self.calls}

        def restore_state(self, state):
            self.calls = state["calls"]

    generator = Generator()
    with pytest.raises(ValueError, match=message):
        run_llamea(
            "cx",
            config,
            generate=generator,
            evaluate_cohort=evaluator,
            candidate_fingerprint=repr,
            resume_state=changed,
        )

    assert evaluator.snapshot_state() == evaluator_before
    assert generator.calls == 41


def test_llamea_evaluator_restore_failure_preserves_generator_state():
    class Generator:
        def __init__(self, calls=0):
            self.calls = calls

        def __call__(self, _candidate, _iteration):
            self.calls += 1
            return "ox"

        def snapshot_state(self):
            return {"calls": self.calls}

        def restore_state(self, state):
            self.calls = state["calls"]

    class Evaluator:
        def __init__(self, value="initial"):
            self.value = value
            self.fail_checkpoint_restore = False

        def __call__(self, cohort):
            return tuple(float(index) for index, _ in enumerate(cohort))

        def snapshot_state(self):
            return {"value": self.value}

        def restore_state(self, state):
            self.value = state["value"]
            if self.fail_checkpoint_restore and self.value == "checkpoint":
                raise RuntimeError("evaluator restore failed")

    config = LLaMEAConfig(iterations=2)
    partial = run_llamea(
        "cx",
        config,
        generate=Generator(),
        evaluate_cohort=Evaluator(),
        candidate_fingerprint=repr,
        max_new_iterations=1,
    )
    assert partial.checkpoint_state is not None
    checkpoint = replace(
        partial.checkpoint_state,
        evaluator_state={"value": "checkpoint"},
    )
    generator = Generator(calls=41)
    evaluator = Evaluator(value="before-restore")
    evaluator.fail_checkpoint_restore = True
    generator_before = generator.snapshot_state()
    evaluator_before = evaluator.snapshot_state()

    with pytest.raises(RuntimeError, match="evaluator restore failed"):
        run_llamea(
            "cx",
            config,
            generate=generator,
            evaluate_cohort=evaluator,
            candidate_fingerprint=repr,
            resume_state=checkpoint,
        )

    assert generator.snapshot_state() == generator_before
    assert evaluator.snapshot_state() == evaluator_before


def _resume_real_llamea(responses, config, tmp_path):
    evaluator = _real_llamea_evaluator()
    partial = run_llamea(
        "cx",
        config,
        generate=_replay_generator(responses),
        evaluate_cohort=evaluator,
        candidate_fingerprint=repr,
        max_new_iterations=1,
    )
    identity = CheckpointIdentity("llamea-real-moead", "llamea-protocol-1")
    checkpoint = tmp_path / "llamea-real-moead.json"
    save_llamea_checkpoint(
        checkpoint,
        identity=identity,
        state=partial.checkpoint_state,
        encode_candidate=str,
    )
    _, state = load_llamea_checkpoint(
        checkpoint, expected_identity=identity, decode_candidate=str
    )
    restored_evaluator = _real_llamea_evaluator()
    resumed = run_llamea(
        "cx",
        config,
        generate=_replay_generator(responses),
        evaluate_cohort=restored_evaluator,
        candidate_fingerprint=repr,
        resume_state=state,
    )
    return resumed, restored_evaluator


def test_llamea_accepts_only_improvements_by_default():
    proposals = iter((3, 1, 2))
    result = run_llamea(
        4,
        LLaMEAConfig(iterations=3),
        generate=lambda _candidate, _iteration: next(proposals),
        evaluate_cohort=_candidate_scores,
        candidate_fingerprint=lambda candidate: repr(candidate),
    )
    assert result.incumbent == 1
    assert result.scores == (4.0, 3.0, 1.0, 1.0)
    assert result.accepted == (True, True, False)
    assert result.proposals == (3, 1, 2)


def test_llamea_can_accept_equal_scores_when_configured():
    result = run_llamea(
        1,
        LLaMEAConfig(iterations=1, accept_equal=True),
        generate=lambda _candidate, _iteration: 2,
        evaluate_cohort=lambda candidates: (1.0,) * len(candidates),
        candidate_fingerprint=lambda candidate: repr(candidate),
    )
    assert result.incumbent == 2
    assert result.accepted == (True,)


def test_evaluation_failure_preserves_last_valid_incumbent_without_fitness():
    checkpoints = []
    proposals = iter((3.0, 2.0))

    def fail_proposal_evaluation(cohort):
        if len(cohort) == 1:
            return (4.0,)
        if cohort[1].candidate_id == "llamea:proposal:1":
            return (4.0, 3.0)
        raise OSError("MOEA worker stopped")

    with pytest.raises(LLaMEAEvaluationError) as captured:
        run_llamea(
            4.0,
            LLaMEAConfig(iterations=2, evaluation_retries=0),
            generate=lambda *_: next(proposals),
            evaluate_cohort=fail_proposal_evaluation,
            candidate_fingerprint=repr,
            checkpoint_observer=checkpoints.append,
        )

    failure = captured.value
    assert failure.candidate_ids == (
        "llamea:proposal:1",
        "llamea:proposal:2",
    )
    assert failure.cause_type == "OSError"
    assert isinstance(failure.__cause__, OSError)
    checkpoint = checkpoints[-1]
    assert checkpoint.completed_iterations == 1
    assert checkpoint.incumbent == 3.0
    assert checkpoint.incumbent_score == 3.0
    assert checkpoint.scores == (4.0, 3.0)
    assert checkpoint.accepted == (True,)
    assert checkpoint.proposals == (3.0,)


def test_first_evaluation_failure_retries_the_same_iteration_identity():
    attempts = iter(("failed", "valid"))
    proposals = iter([3.0])

    def evaluate(cohort):
        if len(cohort) == 1:
            return (4.0,)
        if next(attempts) == "failed":
            raise OSError("MOEA worker stopped")
        return (4.0, 3.0)

    result = run_llamea(
        4.0,
        LLaMEAConfig(iterations=1, generation_retries=1, evaluation_retries=1),
        generate=lambda _candidate, _iteration: next(proposals),
        evaluate_cohort=evaluate,
        candidate_fingerprint=repr,
    )

    assert result.iterations == 1
    assert result.proposals == (3.0,)
    assert result.accepted == (True,)
    assert result.incumbent_id == "llamea:proposal:1"
    assert not result.generation_failures


def test_circuit_breaker_skips_failed_proposal_without_generation_retry_budget():
    proposals = iter([3.0, 2.0])
    calls = 0

    def evaluate(cohort):
        nonlocal calls
        if len(cohort) == 1:
            return (4.0,)
        calls += 1
        if calls == 1:
            raise LLaMEAEvaluationError(
                tuple(item.candidate_id for item in cohort),
                "CircuitBreaker",
                retryable=False,
            )
        return (4.0, 2.0)

    result = run_llamea(
        4.0,
        LLaMEAConfig(iterations=1, generation_retries=0, evaluation_retries=0),
        generate=lambda _candidate, _iteration: next(proposals),
        evaluate_cohort=evaluate,
        candidate_fingerprint=repr,
    )

    assert calls == 2
    assert result.proposals == (2.0,)
    assert result.generation_failures[0].cause_type == "CircuitBreaker"


def test_worker_failure_retries_then_moves_to_next_proposal():
    proposals = iter([3.0, 2.0])

    def evaluate(cohort):
        if len(cohort) == 1:
            return (4.0,)
        if cohort[1].candidate == 3.0:
            raise LLaMEAEvaluationError(
                tuple(item.candidate_id for item in cohort),
                "OSError",
                retryable=True,
            )
        return (4.0, 2.0)

    result = run_llamea(
        4.0,
        LLaMEAConfig(iterations=1, generation_retries=1, evaluation_retries=0),
        generate=lambda _candidate, _iteration: next(proposals),
        evaluate_cohort=evaluate,
        candidate_fingerprint=repr,
    )

    assert result.iterations == 1
    assert result.proposals == (2.0,)
    assert [failure.cause_type for failure in result.generation_failures] == ["OSError"]


def test_repeated_worker_failure_exhausts_generation_budget(monkeypatch):
    import mohh.search.llamea.loop as loop_module

    monkeypatch.setattr(loop_module, "sleep", lambda _seconds: None)
    generated = []
    evaluations = 0

    def evaluate(cohort):
        nonlocal evaluations
        if len(cohort) == 1:
            return (4.0,)
        evaluations += 1
        raise LLaMEAEvaluationError(
            tuple(item.candidate_id for item in cohort),
            "OSError",
            retryable=True,
        )

    with pytest.raises(RuntimeError, match="generation retry budget is exhausted"):
        run_llamea(
            4.0,
            LLaMEAConfig(
                iterations=1, generation_retries=2, evaluation_retries=0
            ),
            generate=lambda *_: generated.append(3.0) or 3.0,
            evaluate_cohort=evaluate,
            candidate_fingerprint=repr,
        )

    assert evaluations == 3
    assert generated == [3.0, 3.0, 3.0]


def test_evaluation_retry_restores_stateful_evaluator_before_retry():
    class StatefulEvaluator:
        def __init__(self):
            self.calls = 0
            self.partial = False

        def __call__(self, cohort):
            if len(cohort) == 1:
                return (4.0,)
            self.calls += 1
            self.partial = True
            if self.calls == 1:
                raise OSError("MOEA worker stopped")
            return (4.0, 3.0)

        def snapshot_state(self):
            return {"partial": self.partial}

        def restore_state(self, state):
            self.partial = bool(state["partial"])

    evaluator = StatefulEvaluator()
    result = run_llamea(
        4.0,
        LLaMEAConfig(iterations=1, generation_retries=1, evaluation_retries=1),
        generate=lambda _candidate, _iteration: 3.0,
        evaluate_cohort=evaluator,
        candidate_fingerprint=repr,
    )

    assert result.iterations == 1
    assert evaluator.calls == 2
    assert evaluator.partial


def test_unbounded_evaluation_retry_keeps_one_proposal_until_infrastructure_recovers(
    monkeypatch,
):
    import mohh.search.llamea.loop as loop_module

    monkeypatch.setattr(loop_module, "sleep", lambda _seconds: None)

    class RecoveringEvaluator:
        def __init__(self):
            self.calls = 0
            self.retries = []

        def __call__(self, cohort):
            if len(cohort) == 1:
                return (4.0,)
            self.calls += 1
            if self.calls < 3:
                raise OSError("temporary worker startup failure")
            return (4.0, 3.0)

        def record_evaluation_retry(self, candidate_ids, retry_number, cause):
            self.retries.append((candidate_ids, retry_number, cause))

    evaluator = RecoveringEvaluator()
    generated = []
    result = run_llamea(
        4.0,
        LLaMEAConfig(iterations=1),
        generate=lambda *_: generated.append(3.0) or 3.0,
        evaluate_cohort=evaluator,
        candidate_fingerprint=repr,
    )

    assert result.iterations == 1
    assert result.proposals == (3.0,)
    assert generated == [3.0]
    assert evaluator.calls == 3
    assert [retry[1] for retry in evaluator.retries] == [1, 2]


def test_operator_repairs_do_not_consume_invalid_response_retry_budget():
    class RecoveringOperator:
        def __init__(self):
            self.calls = 0

        def __call__(self, cohort):
            if len(cohort) == 1:
                return (4.0,)
            self.calls += 1
            if self.calls < 4:
                raise SandboxUnavailable("operator runtime failure", retryable=False)
            return (4.0, 3.0)

    evaluator = RecoveringOperator()
    generated = []
    result = run_llamea(
        4.0,
        LLaMEAConfig(iterations=1, generation_retries=1),
        generate=lambda *_: generated.append(3.0) or 3.0,
        evaluate_cohort=evaluator,
        candidate_fingerprint=repr,
    )

    assert result.iterations == 1
    assert generated == [3.0, 3.0, 3.0, 3.0]
    assert evaluator.calls == 4


def test_operator_repair_failure_is_not_recorded_as_llm_response():
    class RecoveringOperator:
        def __init__(self):
            self.calls = 0

        def __call__(self, cohort):
            if len(cohort) == 1:
                return (4.0,)
            self.calls += 1
            if self.calls == 1:
                raise SandboxUnavailable("isolated execution timed out")
            return (4.0, 3.0)

    class Generator:
        def __init__(self):
            self.calls = 0
            self.repair_feedback = []

        def __call__(self, *_):
            self.calls += 1
            return 3.0

        def generate_with_feedback(self, _candidate, _iteration, feedback):
            self.repair_feedback.append(feedback)
            return self(_candidate, _iteration)

        def remember_evaluation_failure(self, _proposal):
            pass

    generator = Generator()
    result = run_llamea(
        4.0,
        LLaMEAConfig(iterations=1, generation_retries=1),
        generate=generator,
        generate_with_feedback=generator.generate_with_feedback,
        evaluate_cohort=RecoveringOperator(),
        candidate_fingerprint=repr,
    )

    assert result.iterations == 1
    assert generator.calls == 2
    failure = result.generation_failures[0]
    assert failure.cause_type == "SandboxTimeout"
    assert failure.request_id is None
    assert not failure.response_received
    assert len(generator.repair_feedback) == 2
    assert generator.repair_feedback[-1].repair_stage == "validation"
    assert generator.repair_feedback[-1].repair_cause_type == "SandboxTimeout"


def test_invalid_generated_proposal_is_checkpointed_and_retried_without_score(tmp_path):
    proposals = iter(("bad", 1.0))
    captured = []

    def generate(_candidate, _iteration):
        proposal = next(proposals)
        if proposal == "bad":
            raise InvalidProposalError("parsing", "SyntaxError")
        return proposal

    result = run_llamea(
        4.0,
        LLaMEAConfig(iterations=1, generation_retries=1),
        generate=generate,
        evaluate_cohort=_candidate_scores,
        candidate_fingerprint=repr,
        checkpoint_observer=captured.append,
    )

    assert result.proposals == (1.0,)
    assert result.scores == (4.0, 1.0)
    assert result.accepted == (True,)
    assert result.iterations == 1
    assert result.generation_failures == (
        result.checkpoint_state.generation_failures[0],
    )
    failure_state = captured[1]
    assert failure_state.completed_iterations == 0
    assert failure_state.incumbent == 4.0
    assert failure_state.incumbent_score == 4.0
    assert failure_state.accepted == ()
    assert failure_state.proposals == ()
    assert failure_state.scores == (4.0,)
    assert failure_state.generation_failures[0].stage == "parsing"
    assert failure_state.generation_failures[0].cause_type == "SyntaxError"
    assert failure_state.generation_failures[0].request_id is None
    assert not failure_state.generation_failures[0].response_received


def test_failed_proposal_checkpoint_round_trips_and_resumes(tmp_path):
    captured = []
    config = LLaMEAConfig(iterations=1, generation_retries=1)

    def fail_generation(*_args):
        raise InvalidProposalError("parsing", "SyntaxError")

    def interrupt_after_first_failure(state):
        captured.append(state)
        if state.generation_failures:
            raise RuntimeError("simulated interruption after checkpoint")

    with pytest.raises(RuntimeError, match="simulated interruption"):
        run_llamea(
            4.0,
            config,
            generate=fail_generation,
            evaluate_cohort=_candidate_scores,
            candidate_fingerprint=repr,
            checkpoint_observer=interrupt_after_first_failure,
        )
    failed = captured[-1]
    path = tmp_path / "failed-proposal.json"
    identity = CheckpointIdentity("failed-proposal", "llamea-v1")
    save_llamea_checkpoint(
        path, identity=identity, state=failed, encode_candidate=float
    )
    _, restored = load_llamea_checkpoint(
        path, expected_identity=identity, decode_candidate=float
    )
    result = run_llamea(
        4.0,
        config,
        generate=lambda *_: 1.0,
        evaluate_cohort=_candidate_scores,
        candidate_fingerprint=repr,
        resume_state=restored,
    )

    assert result.generation_failures == failed.generation_failures
    assert result.proposals == (1.0,)
    assert result.accepted == (True,)


def test_invalid_generated_proposal_is_persisted_before_retry_budget_error():
    captured = []

    def generate(_candidate, _iteration):
        raise InvalidProposalError("validation", "ValueError")

    with pytest.raises(InvalidProposalError):
        run_llamea(
            4.0,
            LLaMEAConfig(iterations=1),
            generate=generate,
            evaluate_cohort=_candidate_scores,
            candidate_fingerprint=repr,
            checkpoint_observer=captured.append,
        )

    failed_state = captured[-1]
    assert failed_state.completed_iterations == 0
    assert failed_state.incumbent == 4.0
    assert failed_state.scores == (4.0,)
    assert failed_state.accepted == ()
    assert failed_state.proposals == ()
    assert failed_state.generation_failures[0].retry == 0


def test_llamea_uses_disabled_feedback_when_no_feedback_generator_is_given():
    result = run_llamea(
        1,
        LLaMEAConfig(iterations=1),
        generate=lambda _candidate, _iteration: 0,
        evaluate_cohort=_candidate_scores,
        candidate_fingerprint=lambda candidate: repr(candidate),
    )
    assert result.feedback == (
        FeedbackArtifact("disabled", None, {}, "no_comparable_cohort"),
    )


def test_llamea_can_compare_incumbent_and_proposal_in_one_cohort():
    calls = []

    def evaluate_cohort(candidates):
        calls.append(tuple((item.candidate_id, item.candidate) for item in candidates))
        return _candidate_scores(candidates)

    result = run_llamea(
        4,
        LLaMEAConfig(iterations=1),
        generate=lambda _candidate, _iteration: 2,
        evaluate_cohort=evaluate_cohort,
        candidate_fingerprint=lambda candidate: repr(candidate),
    )
    assert result.incumbent == 2
    assert calls == [
        (("llamea:initial", 4),),
        (("llamea:initial", 4), ("llamea:proposal:1", 2)),
    ]
    assert result.scores == (4.0, 2.0)


def test_llamea_uses_cohort_incumbent_score_for_acceptance():
    calls = 0

    def evaluate_cohort(candidates):
        nonlocal calls
        calls += 1
        return (10.0,) if len(candidates) == 1 else (10.0, 11.0)

    result = run_llamea(
        4,
        LLaMEAConfig(iterations=1),
        generate=lambda _candidate, _iteration: 3,
        evaluate_cohort=evaluate_cohort,
        candidate_fingerprint=lambda candidate: repr(candidate),
    )
    assert result.accepted == (False,)
    assert result.scores == (10.0, 10.0)


def test_llamea_rejects_invalid_budget():
    with pytest.raises(ValueError, match="positive"):
        LLaMEAConfig(iterations=0)

    with pytest.raises(ValueError, match="integer"):
        LLaMEAConfig(iterations=True)
    with pytest.raises(ValueError, match="boolean"):
        LLaMEAConfig(accept_equal=1)


def test_llamea_result_rejects_incomplete_trace():
    from mohh.search.llamea.search import LLaMEAResult

    with pytest.raises(ValueError, match="proposal trace"):
        LLaMEAResult("candidate", 1.0, (1.0, 1.0), (True,), 1)


def test_llamea_result_rejects_inconsistent_incumbent_score():
    from mohh.search.llamea.search import LLaMEAResult

    with pytest.raises(ValueError, match="match the final score"):
        LLaMEAResult(
            "candidate",
            2.0,
            (1.0, 1.0),
            (False,),
            1,
            proposals=("candidate",),
        )


def test_llamea_result_rejects_malformed_trace_types():
    from mohh.search.llamea.search import LLaMEAResult

    with pytest.raises(ValueError, match="acceptance trace"):
        LLaMEAResult("candidate", 1.0, (1.0, 1.0), (1,), 1, proposals=("next",))
    with pytest.raises(ValueError, match="feedback trace"):
        LLaMEAResult(
            "candidate",
            1.0,
            (1.0, 1.0),
            (False,),
            1,
            feedback=(object(),),
            proposals=("next",),
        )


def test_llamea_rejects_non_finite_scores():
    with pytest.raises(ValueError, match="finite"):
        run_llamea(
            1,
            LLaMEAConfig(iterations=2, evaluation_retries=0),
            generate=lambda *_: 2,
            evaluate_cohort=lambda _candidates: (float("nan"),),
            candidate_fingerprint=lambda candidate: repr(candidate),
        )

    with pytest.raises(ValueError, match="finite numeric score"):
        run_llamea(
            1,
            LLaMEAConfig(iterations=1),
            generate=lambda *_: 2,
            evaluate_cohort=lambda _candidates: ("bad",),
            candidate_fingerprint=lambda candidate: repr(candidate),
        )

    with pytest.raises(ValueError, match="numeric score"):
        run_llamea(
            1,
            LLaMEAConfig(iterations=1),
            generate=lambda *_: 2,
            evaluate_cohort=lambda _candidates: ("1",),
            candidate_fingerprint=lambda candidate: repr(candidate),
        )


def test_llamea_rejects_cohort_with_wrong_number_of_scores():
    with pytest.raises(ValueError, match="one score per candidate"):
        run_llamea(
            1,
            LLaMEAConfig(iterations=1),
            generate=lambda *_: 2,
            evaluate_cohort=lambda _candidates: (1.0,),
            candidate_fingerprint=lambda candidate: repr(candidate),
        )


def test_llamea_rejects_invalid_feedback_artifact():
    with pytest.raises(ValueError, match="FeedbackArtifact"):
        run_llamea(
            1,
            LLaMEAConfig(iterations=2, evaluation_retries=0),
            generate=lambda *_: 2,
            generate_with_feedback=lambda *_: 2,
            evaluate_cohort=_candidate_scores,
            candidate_fingerprint=lambda candidate: repr(candidate),
            feedback_factory=lambda *_: None,
        )


def test_llamea_rejects_feedback_factory_without_feedback_aware_generator():
    with pytest.raises(ValueError, match="feedback-aware generator"):
        run_llamea(
            1,
            LLaMEAConfig(iterations=2),
            generate=lambda *_: 2,
            evaluate_cohort=_candidate_scores,
            candidate_fingerprint=lambda candidate: repr(candidate),
            feedback_factory=lambda *_: FeedbackArtifact("disabled", None, {}),
        )


def test_llamea_records_feedback_without_changing_evaluation():
    observed = []
    evaluator = _SnapshotScorer()
    feedback_sources = []

    def feedback_factory(_candidate, _score, _iteration):
        snapshot = evaluator.ranking_snapshot
        assert snapshot is not None
        artifact = FeedbackArtifact(
            "ranking", snapshot.snapshot_id, dict(snapshot.fitness)
        )
        feedback_sources.append(artifact)
        return artifact

    result = run_llamea(
        2,
        LLaMEAConfig(iterations=2),
        generate=lambda candidate, _iteration: candidate - 1,
        evaluate_cohort=evaluator,
        candidate_fingerprint=lambda candidate: repr(candidate),
        feedback_factory=feedback_factory,
        generate_with_feedback=lambda candidate, _iteration, artifact: (
            observed.append(artifact) or candidate - 1
        ),
    )
    assert result.incumbent == 0
    assert result.feedback[0].reason == "no_comparable_cohort"
    assert result.feedback[0].values == {}
    assert result.feedback[1].context_id == feedback_sources[0].context_id
    assert observed == list(result.feedback)


def test_llamea_rejects_feedback_from_a_different_ranking_snapshot():
    evaluator = _real_llamea_evaluator()

    def stale_feedback(_candidate, _score, _iteration):
        snapshot = evaluator.ranking_snapshot
        assert snapshot is not None
        return FeedbackArtifact("ranking", "stale-snapshot", dict(snapshot.fitness))

    with pytest.raises(ValueError, match="active snapshot"):
        run_llamea(
            "cx",
            LLaMEAConfig(iterations=2),
            generate=lambda _candidate, _iteration: "ox",
            generate_with_feedback=lambda _candidate, _iteration, _feedback: "ox",
            evaluate_cohort=evaluator,
            candidate_fingerprint=repr,
            feedback_factory=stale_feedback,
        )


def test_llamea_runs_with_provider_feedback_adapter():
    provider = MockProvider(LlmResponse("2", "mock"))
    prompts = []
    generator = LlmProposalGenerator(
        provider,
        "mock",
        render=lambda candidate: str(candidate),
        render_feedback=lambda candidate, feedback: (
            prompts.append(f"{candidate}:{feedback.policy}:{feedback.context_id}")
            or prompts[-1]
        ),
        parse=int,
        configuration_id="provider-feedback-prompt-v1",
    )
    evaluator = _SnapshotScorer()
    feedback_sources = []

    def feedback_factory(_candidate, _score, _iteration):
        snapshot = evaluator.ranking_snapshot
        assert snapshot is not None
        artifact = FeedbackArtifact(
            "ranking", snapshot.snapshot_id, dict(snapshot.fitness)
        )
        feedback_sources.append(artifact)
        return artifact

    result = run_llamea(
        1,
        LLaMEAConfig(iterations=2),
        generate=generator,
        generate_with_feedback=generator.generate_with_feedback,
        feedback_factory=feedback_factory,
        evaluate_cohort=evaluator,
        candidate_fingerprint=lambda candidate: repr(candidate),
    )
    assert result.incumbent == 1
    assert result.feedback[0].reason == "no_comparable_cohort"
    assert result.feedback[1].context_id == feedback_sources[0].context_id
    assert prompts == [f"1:ranking:{feedback_sources[0].context_id}"]
    assert all(record.prompt_sha256 for record in provider.request_records)


def test_provider_validates_generated_source_before_parsing():
    provider = MockProvider(LlmResponse("import os\ndef op(x):\n    return x", "mock"))
    generator = LlmProposalGenerator(
        provider,
        "mock",
        render=lambda candidate: str(candidate),
        parse=lambda text: text,
        validate=validate_source,
    )
    with pytest.raises(ValueError, match="proposal validation failed"):
        generator("candidate", 0)


def test_transition_checkpoints_match_full_real_moead_state(tmp_path, monkeypatch):
    from mohh.infrastructure.checkpoints import llamea_delta
    from mohh.infrastructure.checkpoints.llamea import checkpoint_document

    monkeypatch.setattr(llamea_delta, "_INTERVAL", 2)
    states = []
    run_llamea(
        "cx",
        LLaMEAConfig(iterations=2),
        generate=_replay_generator(_replay_llamea_setup()),
        evaluate_cohort=_real_llamea_evaluator(),
        candidate_fingerprint=repr,
        checkpoint_observer=states.append,
    )
    identity = CheckpointIdentity("llamea-real-moead", "llamea-protocol-1")
    series = llamea_delta.CheckpointSeries()
    assert len(states) == 3
    for i, state in enumerate(states):
        path = tmp_path / f"checkpoint-{i:06d}.json"
        expected = checkpoint_document(identity, state, str)
        path.write_bytes(series.boundary(expected["identity"], state, str, final=False))
        assert llamea_delta.read_series(path) == expected
        _, restored = load_llamea_checkpoint(
            path, expected_identity=identity, decode_candidate=str
        )
        assert restored.completed_iterations == i
    assert b"llamea-delta-2" in (tmp_path / "checkpoint-000001.json").read_bytes()
    assert b"llamea-checkpoint-1" in path.read_bytes()


def test_incremental_retry_and_rejection_reconstruct_full_state(tmp_path):
    from mohh.infrastructure.checkpoints.llamea import checkpoint_document
    from mohh.infrastructure.checkpoints.llamea_delta import (
        CheckpointSeries,
        read_series,
    )

    states = []
    attempts = iter([None, 1.0, 3.0])

    def generate(*_args):
        value = next(attempts)
        if value is None:
            raise InvalidProposalError("parsing", "SyntaxError")
        return value

    result = run_llamea(
        2.0,
        LLaMEAConfig(iterations=2, generation_retries=1),
        generate=generate,
        evaluate_cohort=_candidate_scores,
        candidate_fingerprint=repr,
        checkpoint_observer=states.append,
    )
    assert result.accepted == (True, False)
    assert len(states) == 4
    series = CheckpointSeries()
    for i, state in enumerate(states):
        full = checkpoint_document(CheckpointIdentity("retry", "v1"), state, float)
        path = tmp_path / f"checkpoint-{i:06d}.json"
        path.write_bytes(series.boundary(full["identity"], state, float, final=False))
        assert read_series(path) == full


def test_worker_outage_reuses_generated_operator(monkeypatch):
    import mohh.search.llamea.loop as loop_module

    pauses = []
    monkeypatch.setattr(loop_module, "sleep", pauses.append)
    generated = []
    calls = []

    def evaluate(cohort):
        if len(cohort) == 1:
            return (4.0,)
        calls.append(cohort[1].candidate)
        if len(calls) == 1:
            raise LLaMEAEvaluationError(
                tuple(item.candidate_id for item in cohort), "OSError", retryable=True
            )
        return (4.0, 2.0)

    result = run_llamea(
        4.0,
        LLaMEAConfig(iterations=1, generation_retries=None, evaluation_retries=0),
        generate=lambda *_: generated.append(2.0) or 2.0,
        evaluate_cohort=evaluate,
        candidate_fingerprint=repr,
    )
    assert result.iterations == 1
    assert generated == [2.0]
    assert calls == [2.0, 2.0]
    assert pauses == [10]
