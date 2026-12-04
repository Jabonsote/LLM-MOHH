"""Adapt LLaMEA candidates to shared historical cohort evaluation."""

from collections.abc import Callable, Mapping
from typing import Generic, TypeVar

from mohh.evaluation import (
    EvaluationContext,
    EvaluationResult,
    EvaluationSubject,
    HistoricalRankingLedger,
)
from mohh.evaluation.permutation import (
    MoeaRunner,
    evaluate_permutation_operator,
)
from mohh.operators.permutation import PairOperator
from mohh.problems.contracts import Problem
from mohh.ranking import ArchiveState, RankingSnapshot

Candidate = TypeVar("Candidate")
OperatorParser = Callable[[Candidate], PairOperator]
_STATE_SCHEMA = "historical-ranking-ledger-2"


class PermutationCohortEvaluator(Generic[Candidate]):
    """Evaluate pending operators and rank each supplied active cohort."""

    def __init__(
        self,
        parse: OperatorParser[Candidate],
        instances: Mapping[str, Problem],
        context: EvaluationContext,
        run_moea: MoeaRunner,
    ) -> None:
        if not instances or set(instances) != set(context.instance_ids):
            raise ValueError("instances must match the evaluation context")
        self._parse = parse
        self._instances = dict(instances)
        self._context = context
        self._run_moea = run_moea
        self._ledger = HistoricalRankingLedger(context)
        self._ranking_snapshot: RankingSnapshot | None = None
        self._candidate_fingerprints: dict[str, str] = {}
        self._active_cohort: tuple[str, ...] = ()

    def __call__(
        self, cohort: tuple[EvaluationSubject[Candidate], ...]
    ) -> tuple[float, ...]:
        if not cohort:
            raise ValueError("candidate cohort must not be empty")
        ids = tuple(subject.candidate_id for subject in cohort)
        if len(set(ids)) != len(ids):
            raise ValueError("candidate identities must be unique in a cohort")
        self._validate_fingerprints(cohort)
        results = tuple(
            self._evaluate(subject)
            for subject in cohort
            if not self._ledger.contains(subject.candidate_id)
        )
        snapshot = self._ledger.publish(results, ids)
        self._candidate_fingerprints.update(
            {subject.candidate_id: subject.candidate_fingerprint for subject in cohort}
        )
        self._ranking_snapshot = snapshot
        self._active_cohort = ids
        return tuple(snapshot.fitness[candidate_id] for candidate_id in ids)

    def _validate_fingerprints(
        self, cohort: tuple[EvaluationSubject[Candidate], ...]
    ) -> None:
        for subject in cohort:
            previous = self._candidate_fingerprints.get(subject.candidate_id)
            if previous is not None and previous != subject.candidate_fingerprint:
                raise ValueError("candidate identity was reused for different content")

    def _evaluate(self, subject: EvaluationSubject[Candidate]) -> EvaluationResult:
        return evaluate_permutation_operator(
            subject.candidate_id,
            self._parse(subject.candidate),
            self._instances,
            self._context,
            self._run_moea,
        )

    @property
    def ranking_snapshot(self) -> RankingSnapshot | None:
        """Expose the last published active-cohort ranking."""
        return self._ranking_snapshot

    def snapshot_state(self) -> Mapping[str, object]:
        """Return archive fronts for checkpoint/replay without executable objects."""
        return {
            "schema": _STATE_SCHEMA,
            "context": _context_payload(self._context),
            "archives": {
                instance: archive.to_payload()
                for instance, archive in self._ledger.archives.items()
            },
            "candidate_fingerprints": dict(self._candidate_fingerprints),
            "active_cohort": list(self._active_cohort),
        }

    def restore_state(self, state: Mapping[str, object]) -> None:
        """Restore archives only when their context and schema are exact."""
        if state.get("schema") != _STATE_SCHEMA:
            raise ValueError("unsupported historical ranking ledger state")
        if state.get("context") != _context_payload(self._context):
            raise ValueError("historical ranking ledger context does not match")
        raw_archives = state.get("archives")
        raw_fingerprints = state.get("candidate_fingerprints")
        raw_active_cohort = state.get("active_cohort")
        if (
            not isinstance(raw_archives, Mapping)
            or not isinstance(raw_fingerprints, Mapping)
            or not isinstance(raw_active_cohort, list)
            or any(
                not isinstance(candidate_id, str) for candidate_id in raw_active_cohort
            )
        ):
            raise ValueError("historical ranking ledger state is incomplete")
        archives = {
            key: ArchiveState.from_payload(value)
            for key, value in raw_archives.items()
            if isinstance(key, str) and isinstance(value, Mapping)
        }
        if len(archives) != len(raw_archives):
            raise ValueError("historical ranking ledger archives are invalid")
        if set(archives) != set(self._context.instance_ids):
            raise ValueError("historical ranking ledger instances are inconsistent")
        fingerprints = {
            candidate_id: value
            for candidate_id, value in raw_fingerprints.items()
            if isinstance(candidate_id, str)
            and isinstance(value, str)
            and value.strip()
        }
        archive_ids = set(next(iter(archives.values())).fronts)
        if (
            len(fingerprints) != len(raw_fingerprints)
            or set(fingerprints) != archive_ids
        ):
            raise ValueError("historical ranking ledger identities are inconsistent")
        active_cohort = tuple(raw_active_cohort)
        if len(set(active_cohort)) != len(active_cohort):
            raise ValueError("historical ranking ledger active cohort is invalid")
        if not set(active_cohort) <= archive_ids:
            raise ValueError("historical ranking ledger active cohort is unknown")
        if archive_ids and not active_cohort:
            raise ValueError("historical ranking ledger active cohort is missing")
        restored_ledger = HistoricalRankingLedger(self._context)
        restored_ledger.restore(archives)
        ranking = restored_ledger.rank(active_cohort) if active_cohort else None
        self._ledger = restored_ledger
        self._candidate_fingerprints = fingerprints
        self._active_cohort = active_cohort
        self._ranking_snapshot = ranking


def _context_payload(context: EvaluationContext) -> dict[str, object]:
    return {
        "context_id": context.context_id,
        "instance_ids": list(context.instance_ids),
        "moea_id": context.moea_id,
        "seed": context.seed,
        "budget_id": context.budget_id,
    }


def permutation_cohort_evaluator(
    parse: OperatorParser[Candidate],
    instances: Mapping[str, Problem],
    context: EvaluationContext,
    run_moea: MoeaRunner,
) -> PermutationCohortEvaluator[Candidate]:
    """Build the stateful evaluator used by LLaMEA and other cohort searches."""
    return PermutationCohortEvaluator(parse, instances, context, run_moea)
