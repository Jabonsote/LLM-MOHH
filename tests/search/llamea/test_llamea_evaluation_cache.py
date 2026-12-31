"""Persistent LLaMEA evaluation cache and ranking invariants."""

import pickle
from types import SimpleNamespace

import numpy as np

from mohh.configuration.models import ComponentConfig
from mohh.evaluation import EvaluationContext, EvaluationResult, EvaluationSubject
from mohh.moea.contracts import MoeaResult
from mohh.search.llamea.evaluation import permutation_cohort_evaluator
from mohh.search.llamea.evaluation_cache import (
    EvaluationCacheConfig,
    PersistentEvaluationCache,
)


def _result(front: list[list[float]], seed: int) -> MoeaResult:
    return MoeaResult(
        front=np.asarray(front, dtype=float),
        solutions=np.asarray([[0, 1]], dtype=np.int64),
        evaluations=1,
        generations=1,
        requested_generations=1,
        completed_generations=1,
        population_size=1,
        seed=seed,
        initial_population=np.asarray([[0, 1]], dtype=np.int64),
        initial_objectives=np.asarray([[0.0, 0.0]], dtype=float),
        status="completed",
    )


class _ConfiguredRunner:
    def __init__(self, calls: list[str]) -> None:
        self._config = ComponentConfig(
            "moead", {"generations": 2, "population_size": 1}
        )
        self._calls = calls

    def __call__(self, operator, _problem, seed):
        self._calls.append(operator)
        front = [[1.0, 4.0]] if operator == "a" else [[4.0, 1.0]]
        return _result(front, seed)


def test_cache_reuses_results_but_reranks_the_current_cohort(tmp_path):
    context = EvaluationContext("cache-test", ("instance",), "moead", 42, "budget")
    config = EvaluationCacheConfig(enabled=True, directory=str(tmp_path / "cache"))
    problem = SimpleNamespace(
        n_var=2,
        n_obj=2,
        content_sha256="a" * 64,
    )
    first_calls: list[str] = []
    first = permutation_cohort_evaluator(
        lambda candidate: candidate,
        {"instance": problem},
        context,
        _ConfiguredRunner(first_calls),
        evaluation_cache=config,
    )
    first((EvaluationSubject("a", "a", "fingerprint-a"),))
    assert first_calls == ["a"]

    second_calls: list[str] = []
    second = permutation_cohort_evaluator(
        lambda candidate: candidate,
        {"instance": problem},
        context,
        _ConfiguredRunner(second_calls),
        evaluation_cache=config,
    )
    scores = second(
        (
            EvaluationSubject("a", "a", "fingerprint-a"),
            EvaluationSubject("b", "b", "fingerprint-b"),
        )
    )

    assert second_calls == ["b"]
    assert second.evaluation_cache_stats == {"hits": 1, "misses": 1}
    assert second.ranking_snapshot is not None
    assert second.ranking_snapshot.candidate_ids == ("a", "b")
    assert len(scores) == 2
    assert second.objective_evaluations == 2
    final = second.rank_candidates(("a", "b"))
    assert final.candidate_ids == ("a", "b")
    assert final.instance_nadirs["instance"].tolist() == [4.0, 4.0]


def test_cache_does_not_replace_an_identical_content_addressed_entry(
    tmp_path, monkeypatch
):
    context = EvaluationContext("cache-test", ("instance",), "moead", 42, "budget")
    problem = SimpleNamespace(
        n_var=2,
        n_obj=2,
        content_sha256="a" * 64,
    )
    cache = PersistentEvaluationCache(
        EvaluationCacheConfig(directory=str(tmp_path)),
        context,
        {"instance": problem},
        _ConfiguredRunner([]),
    )
    result = EvaluationResult("candidate", context, {"instance": [[1.0, 2.0]]}, 1)
    cache.put("b" * 64, result)

    def unexpected_replace(*_args):
        raise AssertionError("identical cache entry should not be rewritten")

    monkeypatch.setattr(
        "mohh.search.llamea.evaluation_cache.replace_bytes", unexpected_replace
    )
    cache.put("b" * 64, result)


def test_distributed_done_result_is_reused_for_a_retry(tmp_path):
    from mohh.search.llamea.evaluation import permutation_cohort_evaluator

    context = EvaluationContext(
        "distributed-retry", ("instance",), "moead", 42, "budget"
    )
    problem = SimpleNamespace(n_var=2, n_obj=2, content_sha256="a" * 64)
    evaluator = permutation_cohort_evaluator(
        lambda candidate: candidate,
        {"instance": problem},
        context,
        _ConfiguredRunner([]),
    )
    queue = tmp_path / "queue" / "done"
    queue.mkdir(parents=True)
    queue.joinpath("000000.pkl").write_bytes(
        pickle.dumps(("candidate", "instance", _result([[1.0, 2.0]], 42)))
    )

    evaluator._remember_distributed_done(queue.parent)
    assembled = evaluator._assemble_distributed(
        (EvaluationSubject("candidate", "candidate", "fingerprint"),)
    )

    assert assembled[0].candidate_id == "candidate"
    assert assembled[0].fronts["instance"].tolist() == [[1.0, 2.0]]

