"""Stateful per-run evaluator using the shared historical ranking protocol."""

from collections.abc import Callable, Mapping
from pathlib import Path
from types import MappingProxyType

from mohh.evaluation import EvaluationContext
from mohh.evaluation.contracts import (
    CandidateInstanceResult,
    EvaluationResult,
    InitialPopulationSnapshot,
)
from mohh.evaluation.history import HistoricalRankingLedger
from mohh.evaluation.permutation import MoeaRunner
from mohh.evaluation.ranking_indicator import ranking_indicator as _ranking_indicator
from mohh.operators.primitives import PrimitiveRegistry
from mohh.problems.contracts import Problem
from mohh.ranking import RankingSnapshot
from mohh.search.ge._evaluator_candidates import pending_results, validate_population
from mohh.search.ge._evaluator_cohort import cohort_fitness, rank_active_cohort
from mohh.search.ge._evaluator_publish import apply_publish
from mohh.search.ge._evaluator_state import (
    EvaluatorCaches,
    restore_evaluator_state,
    snapshot_evaluator_state,
)
from mohh.search.ge.core import Individual


class HistoricalPermutationEvaluator:
    """Cache candidate fronts and expose ranks from one growing archive."""

    def __init__(
        self,
        instances: Mapping[str, Problem],
        context: EvaluationContext,
        run_moea: MoeaRunner,
        registry: PrimitiveRegistry | None = None,
        workers: int = 0,
        on_candidate: Callable[[object, EvaluationResult, float | None], None]
        | None = None,
        progress_path: str | Path | None = None,
    ) -> None:
        if not instances or set(instances) != set(context.instance_ids):
            raise ValueError("instances must match the evaluation context")
        if type(workers) is not int or workers < 0:
            raise ValueError("workers must be a non-negative integer")
        self._instances = dict(instances)
        self._context = context
        self._run_moea = run_moea
        self._workers = workers
        self._on_candidate = on_candidate
        self._progress_path = None if progress_path is None else str(progress_path)
        self._population_plan_id = getattr(run_moea, "population_plan_id", None)
        self._population_plan = getattr(run_moea, "population_plan", None)
        self._registry = registry
        self._ledger = HistoricalRankingLedger(context, _ranking_indicator(run_moea))
        self._caches = EvaluatorCaches()
        self._ranking: RankingSnapshot | None = None

    def __call__(self, population: tuple[Individual, ...]) -> tuple[float, ...]:
        """Evaluate unseen individuals, then return current historical ranks."""
        validate_population(population)
        pending, identities = pending_results(
            population,
            self._caches.genomes,
            self._instances,
            self._context,
            self._run_moea,
            self._registry,
            self._workers,
            self._progress_path,
        )

        cohort = tuple(item.candidate_id for item in population)
        if pending:
            self._publish(pending, identities, cohort)
            if self._on_candidate is not None:
                values = self._fitness_values(population)
                fitness = {
                    item.candidate_id: value
                    for item, value in zip(population, values, strict=True)
                }
                by_id = {item.candidate_id: item for item in population}
                for result in pending:
                    self._on_candidate(
                        by_id[result.candidate_id],
                        result,
                        fitness.get(result.candidate_id),
                    )
        elif cohort != self._caches.active_cohort:
            self._rank_active(cohort)
        return self._fitness_values(population)

    @property
    def progress_path(self) -> Path | None:
        """Append-only operator/instance progress log for this GE run."""
        return None if self._progress_path is None else Path(self._progress_path)

    def refresh_progress_snapshot(self) -> Path | None:
        if self._progress_path is None:
            return None
        from mohh.search.llamea.evaluation_progress import write_progress_snapshot

        return write_progress_snapshot(self._progress_path)

    def refresh(self, population: tuple[Individual, ...]) -> tuple[float, ...]:
        """Recompute ranks for a requested cohort without repeating evaluations."""
        self._rank_active(tuple(item.candidate_id for item in population))
        return self._fitness_values(population)

    @property
    def evaluation_count(self) -> int:
        """Objective evaluations reported by cached MOEA results."""
        return sum(self._caches.evaluations.values())

    @property
    def objective_evaluations(self) -> int:
        """Objective evaluations reported by the completed MOEA executions."""
        return self.evaluation_count

    @property
    def ranking_snapshot(self) -> RankingSnapshot | None:
        """Latest immutable ranking for the active cohort."""
        return self._ranking

    def rank_all_candidates(self) -> RankingSnapshot:
        """Return the current ranking for every cached candidate.

        This is deliberately non-mutating: reporting archives may inspect the
        complete historical ranking without changing the active evolutionary
        cohort or the fitness values used by replacement.
        """
        return self.rank_candidates(tuple(self._caches.genomes))

    def rank_candidates(self, candidate_ids: tuple[str, ...]) -> RankingSnapshot:
        """Re-rank cached fronts for a frozen finalist set without reevaluation."""
        if not candidate_ids:
            raise ValueError("finalist candidate IDs must be nonempty")
        return rank_active_cohort(self._ledger, self._caches.genomes, candidate_ids)

    @property
    def candidate_instance_results(
        self,
    ) -> Mapping[str, Mapping[str, CandidateInstanceResult]]:
        """Exact decision sets and source count metrics keyed by candidate."""
        return self._caches.instance_views()

    @property
    def initial_populations(self) -> Mapping[str, InitialPopulationSnapshot]:
        """One immutable initial MOEA cohort per context instance."""
        return MappingProxyType(dict(self._caches.initial_populations))

    def snapshot_state(self) -> Mapping[str, object]:
        """Serialize ranking history without provider or executable objects."""
        return snapshot_evaluator_state(
            self._context,
            self._ledger.archives,
            self._caches,
            self.evaluation_count,
            self._population_plan_id,
            self._ledger.indicator,
        )

    def restore_state(self, state: Mapping[str, object]) -> None:
        """Restore and validate historical state before a resumed search."""
        restored = restore_evaluator_state(
            state,
            self._context,
            self._population_plan_id,
            self._population_plan,
            self._ledger.indicator,
        )
        self._ledger.restore(restored.archives)
        self._caches.apply(restored)
        self._ranking = restored.ranking

    def _fitness_values(self, population: tuple[Individual, ...]) -> tuple[float, ...]:
        """Return scores from the ranking already published for this cohort."""
        return cohort_fitness(self._caches.genomes, self._ranking, population)

    def _publish(
        self,
        pending: list[EvaluationResult],
        identities: Mapping[str, tuple[int, ...]],
        active_cohort: tuple[str, ...],
    ) -> None:
        self._ranking = apply_publish(
            self._ledger,
            pending,
            identities,
            active_cohort,
            self._context,
            self._caches,
        )
        self._caches.active_cohort = active_cohort

    def _rank_active(self, candidate_ids: tuple[str, ...]) -> None:
        ranking = rank_active_cohort(self._ledger, self._caches.genomes, candidate_ids)
        self._caches.active_cohort = candidate_ids
        self._ranking = ranking
