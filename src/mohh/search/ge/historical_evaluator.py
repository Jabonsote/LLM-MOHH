"""Stateful per-run evaluator using the shared historical ranking protocol."""

from collections.abc import Mapping
from types import MappingProxyType

from mohh.evaluation import EvaluationContext
from mohh.evaluation.contracts import (
    CandidateInstanceResult,
    EvaluationResult,
    InitialPopulationSnapshot,
)
from mohh.evaluation.history import HistoricalRankingLedger
from mohh.evaluation.permutation import MoeaRunner
from mohh.operators.primitives import PrimitiveRegistry
from mohh.problems.contracts import Problem
from mohh.ranking import RankingSnapshot
from mohh.search.ge._evaluator_candidates import pending_results, validate_population
from mohh.search.ge._evaluator_plan_validation import validate_restored_population_plan
from mohh.search.ge._evaluator_results import prepare_published_results
from mohh.search.ge.core import Individual
from mohh.search.ge.evaluator_checkpoint import decode_state, encode_state


class HistoricalPermutationEvaluator:
    """Cache candidate fronts and expose ranks from one growing archive."""

    def __init__(
        self,
        instances: Mapping[str, Problem],
        context: EvaluationContext,
        run_moea: MoeaRunner,
        registry: PrimitiveRegistry | None = None,
    ) -> None:
        if not instances or set(instances) != set(context.instance_ids):
            raise ValueError("instances must match the evaluation context")
        self._instances = dict(instances)
        self._context = context
        self._run_moea = run_moea
        self._population_plan_id = getattr(run_moea, "population_plan_id", None)
        self._population_plan = getattr(run_moea, "population_plan", None)
        self._registry = registry
        self._ledger = HistoricalRankingLedger(context)
        self._genomes: dict[str, tuple[int, ...]] = {}
        self._evaluations_by_candidate: dict[str, int] = {}
        self._instance_results_by_candidate: dict[
            str, dict[str, CandidateInstanceResult]
        ] = {}
        self._initial_populations: dict[str, InitialPopulationSnapshot] = {}
        self._ranking: RankingSnapshot | None = None
        self._active_cohort: tuple[str, ...] = ()

    def __call__(self, population: tuple[Individual, ...]) -> tuple[float, ...]:
        """Evaluate unseen individuals, then return current historical ranks."""
        validate_population(population)
        pending, identities = self._pending_results(population)
        if pending:
            self._publish(
                pending, identities, tuple(item.candidate_id for item in population)
            )
        elif tuple(item.candidate_id for item in population) != self._active_cohort:
            self._rank_active(tuple(item.candidate_id for item in population))
        return self._fitness_values(population)

    def refresh(self, population: tuple[Individual, ...]) -> tuple[float, ...]:
        """Recompute ranks for a requested cohort without repeating evaluations."""
        self._rank_active(tuple(item.candidate_id for item in population))
        return self._fitness_values(population)

    @property
    def evaluation_count(self) -> int:
        """Objective evaluations reported by cached MOEA results."""
        return sum(self._evaluations_by_candidate.values())

    @property
    def objective_evaluations(self) -> int:
        """Objective evaluations reported by the completed MOEA executions."""
        return self.evaluation_count

    @property
    def ranking_snapshot(self) -> RankingSnapshot | None:
        """Latest immutable ranking for the active cohort."""
        return self._ranking

    @property
    def candidate_instance_results(
        self,
    ) -> Mapping[str, Mapping[str, CandidateInstanceResult]]:
        """Exact decision sets and source count metrics keyed by candidate."""
        return MappingProxyType(
            {
                candidate: MappingProxyType(dict(instances))
                for candidate, instances in self._instance_results_by_candidate.items()
            }
        )

    @property
    def initial_populations(self) -> Mapping[str, InitialPopulationSnapshot]:
        """One immutable initial MOEA cohort per context instance."""
        return MappingProxyType(dict(self._initial_populations))

    def snapshot_state(self) -> Mapping[str, object]:
        """Serialize ranking history without provider or executable objects."""
        return encode_state(
            self._context,
            self._ledger.archives,
            self._genomes,
            self._evaluations_by_candidate,
            self.evaluation_count,
            self._active_cohort,
            self._instance_results_by_candidate,
            self._initial_populations,
            self._population_plan_id,
        )

    def restore_state(self, state: Mapping[str, object]) -> None:
        """Restore and validate historical state before a resumed search."""
        schema = state.get("schema")
        recorded_plan_id = (
            state.get("population_plan_id")
            if schema == "ge-historical-evaluator-8"
            else None
        )
        if recorded_plan_id != self._population_plan_id:
            raise ValueError("historical evaluator population plan does not match")
        (
            archives,
            genomes,
            evaluations,
            instance_results,
            initial_populations,
            active_cohort,
            ranking,
        ) = decode_state(state, self._context)
        validate_restored_population_plan(
            initial_populations, self._population_plan, genomes
        )
        self._ledger.restore(archives)
        self._genomes = genomes
        self._evaluations_by_candidate = evaluations
        self._instance_results_by_candidate = instance_results
        self._initial_populations = initial_populations
        self._active_cohort = active_cohort
        self._ranking = ranking

    def _fitness_values(self, population: tuple[Individual, ...]) -> tuple[float, ...]:
        """Return scores from the ranking already published for this cohort."""
        try:
            return tuple(self._fitness(item) for item in population)
        except KeyError as error:
            raise ValueError("population contains an unevaluated candidate") from error

    def _fitness(self, item: Individual) -> float:
        if self._genomes.get(item.candidate_id) != item.genome:
            raise ValueError("candidate identity was reused for another genome")
        if self._ranking is None:
            raise ValueError("historical evaluator has no ranked candidates")
        return self._ranking.fitness[item.candidate_id]

    def _pending_results(
        self, population: tuple[Individual, ...]
    ) -> tuple[list[EvaluationResult], dict[str, tuple[int, ...]]]:
        return pending_results(
            population,
            self._genomes,
            self._instances,
            self._context,
            self._run_moea,
            self._registry,
        )

    def _publish(
        self,
        pending: list[EvaluationResult],
        identities: Mapping[str, tuple[int, ...]],
        active_cohort: tuple[str, ...],
    ) -> None:
        prepared_results, prepared_initial = prepare_published_results(
            pending, self._context, self._initial_populations
        )
        ranking = self._ledger.publish(tuple(pending), active_cohort)
        self._genomes.update(identities)
        self._evaluations_by_candidate.update(
            {result.candidate_id: result.evaluations for result in pending}
        )
        self._instance_results_by_candidate.update(prepared_results)
        self._initial_populations.update(prepared_initial)
        self._active_cohort = active_cohort
        self._ranking = ranking

    def _rank_active(self, candidate_ids: tuple[str, ...]) -> None:
        if not self._ledger.archives or not candidate_ids:
            raise ValueError("historical evaluator requires an active cohort")
        if any(candidate not in self._genomes for candidate in candidate_ids):
            raise ValueError("active cohort contains an unevaluated candidate")
        self._active_cohort = candidate_ids
        self._ranking = self._ledger.rank(candidate_ids)
