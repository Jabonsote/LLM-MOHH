"""Shared historical-front state for cohort-based search evaluators."""

from collections.abc import Mapping
from types import MappingProxyType

import numpy as np

from mohh.evaluation.contracts import (
    EvaluationContext,
    EvaluationResult,
    validate_result,
)
from mohh.ranking.archive import ArchiveState, add_fronts, empty_archive
from mohh.ranking.models import RankingSnapshot


class HistoricalRankingLedger:
    """Keep per-instance fronts and rank only an explicitly active cohort."""

    def __init__(
        self, context: EvaluationContext, indicator: str = "hypervolume"
    ) -> None:
        if indicator not in ("hypervolume", "riesz"):
            raise ValueError(f"unsupported ranking indicator: {indicator!r}")
        self._context = context
        self._indicator = indicator
        self._archives = {
            instance: empty_archive(context.archive_id(instance))
            for instance in context.instance_ids
        }

    @property
    def indicator(self) -> str:
        """Quality indicator used to rank the active cohort."""
        return self._indicator

    @property
    def archives(self) -> Mapping[str, ArchiveState]:
        """Expose the immutable archive states through a read-only mapping."""
        return MappingProxyType(dict(self._archives))

    def contains(self, candidate_id: str) -> bool:
        """Report whether the candidate is present in every instance archive.

        A candidate is contained only when all per-instance archives hold it,
        since the ledger ranks candidates across the whole evaluation context.
        """
        return all(
            candidate_id in archive.fronts for archive in self._archives.values()
        )

    def publish(
        self,
        results: tuple[EvaluationResult, ...],
        cohort_ids: tuple[str, ...],
    ) -> RankingSnapshot:
        """Atomically add completed results and rank the supplied cohort."""
        from mohh.ranking.historical import rank_archives

        if not results:
            return self.rank(cohort_ids)
        updated = dict(self._archives)
        seen: set[str] = set()
        for result in results:
            validate_result(result)
            if result.context != self._context:
                raise ValueError("historical result context does not match")
            if result.candidate_id in seen:
                raise ValueError("historical results contain duplicate candidates")
            seen.add(result.candidate_id)
            for instance in self._context.instance_ids:
                archive = updated[instance]
                previous = archive.fronts.get(result.candidate_id)
                front = result.fronts[instance]
                if previous is not None:
                    if not np.array_equal(previous, front):
                        raise ValueError("candidate identity has conflicting results")
                    continue
                # Batch insertion is applied below after validating all
                # candidate identities for this instance.
        for instance in self._context.instance_ids:
            additions = {
                result.candidate_id: result.fronts[instance]
                for result in results
                if result.candidate_id not in updated[instance].fronts
            }
            updated[instance] = add_fronts(updated[instance], additions)
        snapshot = rank_archives(self._context, updated, cohort_ids, self._indicator)
        self._archives = updated
        return snapshot

    def rank(self, cohort_ids: tuple[str, ...]) -> RankingSnapshot:
        """Refresh fitnesses for an ordered active cohort without new evaluations."""
        from mohh.ranking.historical import rank_archives

        return rank_archives(self._context, self._archives, cohort_ids, self._indicator)

    def restore(self, archives: Mapping[str, ArchiveState]) -> None:
        """Replace state only after checking instance and context identities."""
        if set(archives) != set(self._context.instance_ids):
            raise ValueError("historical archives do not match evaluation instances")
        for instance, archive in archives.items():
            expected = self._context.archive_id(instance)
            if archive.context_id != expected:
                raise ValueError("historical archive context does not match")
        cohorts = {frozenset(item.fronts) for item in archives.values()}
        if len(cohorts) != 1:
            raise ValueError("historical archives contain inconsistent candidates")
        self._archives = dict(archives)
