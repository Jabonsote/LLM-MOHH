"""Adapt LLaMEA candidates to shared historical cohort evaluation."""

from collections.abc import Mapping
from typing import Generic

from mohh.core.parallel import parallel_map
from mohh.evaluation import (
    EvaluationContext,
    EvaluationResult,
    EvaluationSubject,
    HistoricalRankingLedger,
    InitialPopulationSnapshot,
)
from mohh.evaluation.permutation import MoeaRunner
from mohh.evaluation.ranking_indicator import ranking_indicator as _ranking_indicator
from mohh.problems.contracts import Problem
from mohh.ranking import RankingSnapshot
from mohh.search.llamea._evaluation_caches import CohortCaches, snapshot_cohort_state
from mohh.search.llamea._evaluation_checkpoint import (
    restore_validated_state,
    validate_cohort_population_plan,
    validate_search_checkpoint_state,
)
from mohh.search.llamea._evaluation_cohort_validation import validated_candidate_ids
from mohh.search.llamea._evaluation_publish import publish_cohort
from mohh.search.llamea._evaluation_runner import evaluate_subject
from mohh.search.llamea._evaluation_types import Candidate, OperatorParser

__all__ = ["PermutationCohortEvaluator", "permutation_cohort_evaluator"]


class PermutationCohortEvaluator(Generic[Candidate]):
    """Evaluate pending operators and rank each supplied active cohort."""

    def __init__(
        self,
        parse: OperatorParser[Candidate],
        instances: Mapping[str, Problem],
        context: EvaluationContext,
        run_moea: MoeaRunner,
        workers: int = 0,
    ) -> None:
        if not instances or set(instances) != set(context.instance_ids):
            raise ValueError("instances must match the evaluation context")
        if type(workers) is not int or workers < 0:
            raise ValueError("workers must be a non-negative integer")
        self._parse = parse
        self._instances = dict(instances)
        self._context = context
        self._run_moea = run_moea
        self._workers = workers
        self._population_plan = getattr(run_moea, "population_plan", None)
        validate_cohort_population_plan(self._population_plan, run_moea, context)
        self._ledger = HistoricalRankingLedger(context, _ranking_indicator(run_moea))
        self._caches = CohortCaches()
        self._ranking_snapshot: RankingSnapshot | None = None

    def __call__(
        self, cohort: tuple[EvaluationSubject[Candidate], ...]
    ) -> tuple[float, ...]:
        candidate_ids = validated_candidate_ids(cohort)
        self._caches.validate_fingerprints(cohort)
        results = tuple(
            parallel_map(
                self._evaluate,
                tuple(
                    subject
                    for subject in cohort
                    if not self._ledger.contains(subject.candidate_id)
                ),
                workers=self._workers,
                threads=True,
            )
        )
        snapshot = publish_cohort(
            self._ledger,
            cohort,
            results,
            candidate_ids,
            self._context,
            self._population_plan,
            self._caches,
        )
        self._ranking_snapshot = snapshot
        return tuple(snapshot.fitness[candidate_id] for candidate_id in candidate_ids)

    def _evaluate(self, subject: EvaluationSubject[Candidate]) -> EvaluationResult:
        return evaluate_subject(
            subject, self._parse, self._instances, self._context, self._run_moea
        )

    @property
    def ranking_snapshot(self) -> RankingSnapshot | None:
        """Expose the last published active-cohort ranking."""
        return self._ranking_snapshot

    @property
    def objective_evaluations(self) -> int:
        """Number of objective evaluations reported by all completed MOEAs."""
        return sum(self._caches.evaluations.values())

    @property
    def initial_populations(self) -> Mapping[str, InitialPopulationSnapshot]:
        """Return immutable snapshots known for each evaluation instance."""
        return self._caches.initial_views()

    def snapshot_state(self) -> Mapping[str, object]:
        """Return archive fronts for checkpoint/replay without executable objects."""
        return snapshot_cohort_state(
            self._context,
            self._ledger,
            self._caches,
            getattr(self._run_moea, "population_plan_id", None),
        )

    def restore_state(self, state: Mapping[str, object]) -> None:
        """Restore archives only when their context and schema are exact."""
        restored = restore_validated_state(
            self._context, state, self._run_moea, self._population_plan
        )
        self._ledger = restored.ledger
        self._caches.apply_restored(restored)
        self._ranking_snapshot = restored.ranking_snapshot

    def validate_search_checkpoint(
        self,
        state: Mapping[str, object],
        candidate_fingerprints: Mapping[str, str],
        active_cohort: tuple[str, ...],
        incumbent_id: str,
        incumbent_score: float,
    ) -> None:
        """Validate cross-component checkpoint invariants without mutation."""
        validate_search_checkpoint_state(
            self._context,
            self._run_moea,
            self._population_plan,
            state,
            candidate_fingerprints,
            active_cohort,
            incumbent_id,
            incumbent_score,
        )


def permutation_cohort_evaluator(
    parse: OperatorParser[Candidate],
    instances: Mapping[str, Problem],
    context: EvaluationContext,
    run_moea: MoeaRunner,
    workers: int = 0,
) -> PermutationCohortEvaluator[Candidate]:
    """Build the stateful evaluator used by LLaMEA and other cohort searches."""
    return PermutationCohortEvaluator(parse, instances, context, run_moea, workers)
