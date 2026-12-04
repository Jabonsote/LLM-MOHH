"""Stateful per-run evaluator using the shared historical ranking protocol."""

from collections.abc import Mapping

from mohh.evaluation import EvaluationContext
from mohh.evaluation.contracts import EvaluationResult
from mohh.evaluation.permutation import MoeaRunner, evaluate_permutation_operator
from mohh.grammar import interpret_permutation
from mohh.operators.primitives import PrimitiveRegistry
from mohh.problems.contracts import Problem
from mohh.ranking import (
    RankingSnapshot,
    add_front,
    empty_archive,
    rank_archives,
)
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
        self._registry = registry
        self._archives = {
            instance: empty_archive(
                f"{context.context_id}/{context.moea_id}/{instance}"
            )
            for instance in context.instance_ids
        }
        self._results: dict[str, EvaluationResult] = {}
        self._genomes: dict[str, tuple[int, ...]] = {}
        self._evaluations_by_candidate: dict[str, int] = {}
        self._ranking: RankingSnapshot | None = None
        self._active_cohort: tuple[str, ...] = ()

    def __call__(self, population: tuple[Individual, ...]) -> tuple[float, ...]:
        """Evaluate unseen individuals, then return current historical ranks."""
        self._validate_population(population)
        pending, identities = self._pending_results(population)
        if pending:
            self._publish(
                pending, identities, tuple(item.candidate_id for item in population)
            )
        else:
            self._rank_active(tuple(item.candidate_id for item in population))
        return self.refresh(population)

    def refresh(self, population: tuple[Individual, ...]) -> tuple[float, ...]:
        """Recompute ranks for a requested cohort without repeating evaluations."""
        self._rank_active(tuple(item.candidate_id for item in population))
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

    @property
    def evaluation_count(self) -> int:
        """Number of unique operator-by-instance MOEA executions performed."""
        return sum(self._evaluations_by_candidate.values())

    @property
    def ranking_snapshot(self) -> RankingSnapshot | None:
        """Latest immutable ranking for the active cohort."""
        return self._ranking

    def snapshot_state(self) -> Mapping[str, object]:
        """Serialize ranking history without provider or executable objects."""
        return encode_state(
            self._context,
            self._archives,
            self._genomes,
            self._evaluations_by_candidate,
            self.evaluation_count,
            self._active_cohort,
        )

    def restore_state(self, state: Mapping[str, object]) -> None:
        """Restore and validate historical state before a resumed search."""
        archives, genomes, evaluations, active_cohort, ranking = decode_state(
            state, self._context
        )
        self._archives = archives
        self._genomes = genomes
        self._evaluations_by_candidate = evaluations
        self._active_cohort = active_cohort
        self._results = {}
        self._ranking = ranking

    def _validate_population(self, population: tuple[Individual, ...]) -> None:
        if not population:
            raise ValueError("GE population must not be empty")
        identities = tuple(item.candidate_id for item in population)
        if len(set(identities)) != len(identities):
            raise ValueError("candidate identities must be unique in a cohort")
        invalid = sorted(
            {
                item.mapping.failure_reason or "UNKNOWN"
                for item in population
                if item.mapping.invalid
            }
        )
        if invalid:
            raise ValueError(
                f"GE cohort contains invalid mappings: {', '.join(invalid)}"
            )

    def _pending_results(
        self, population: tuple[Individual, ...]
    ) -> tuple[list[EvaluationResult], dict[str, tuple[int, ...]]]:
        pending = []
        identities: dict[str, tuple[int, ...]] = {}
        for item in population:
            candidate_id = item.candidate_id
            if candidate_id in self._genomes:
                if self._genomes[candidate_id] != item.genome:
                    raise ValueError("candidate identity was reused for another genome")
                continue
            operator = interpret_permutation(
                item.mapping.phenotype, self._registry
            ).implementation
            pending.append(
                evaluate_permutation_operator(
                    candidate_id,
                    operator,
                    self._instances,
                    self._context,
                    self._run_moea,
                )
            )
            identities[candidate_id] = item.genome
        return pending, identities

    def _publish(
        self,
        pending: list[EvaluationResult],
        identities: Mapping[str, tuple[int, ...]],
        active_cohort: tuple[str, ...],
    ) -> None:
        archives = dict(self._archives)
        for result in pending:
            for instance in self._context.instance_ids:
                archives[instance] = add_front(
                    archives[instance], result.candidate_id, result.fronts[instance]
                )
        ranking = rank_archives(self._context, archives, active_cohort)
        self._archives = archives
        self._results.update({result.candidate_id: result for result in pending})
        self._genomes.update(identities)
        self._evaluations_by_candidate.update(
            {result.candidate_id: result.evaluations for result in pending}
        )
        self._active_cohort = active_cohort
        self._ranking = ranking

    def _rank_active(self, candidate_ids: tuple[str, ...]) -> None:
        if not self._archives or not candidate_ids:
            raise ValueError("historical evaluator requires an active cohort")
        if any(candidate not in self._genomes for candidate in candidate_ids):
            raise ValueError("active cohort contains an unevaluated candidate")
        self._active_cohort = candidate_ids
        self._ranking = rank_archives(self._context, self._archives, candidate_ids)
