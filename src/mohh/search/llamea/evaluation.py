"""Adapt LLaMEA candidates to shared historical cohort evaluation."""

from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Generic, TypeVar

import numpy as np

from mohh.evaluation import (
    EvaluationContext,
    EvaluationResult,
    EvaluationSubject,
    HistoricalRankingLedger,
    InitialPopulationCohort,
    InitialPopulationSnapshot,
)
from mohh.evaluation.permutation import (
    MoeaRunner,
    evaluate_permutation_operator,
)
from mohh.operators.permutation import PairOperator
from mohh.problems.contracts import Problem
from mohh.ranking import RankingSnapshot
from mohh.search.llamea.evaluation_state import (
    restore_evaluator_state,
    snapshot_evaluator_state,
    validate_search_checkpoint,
)

Candidate = TypeVar("Candidate")
OperatorParser = Callable[[Candidate], PairOperator]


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
        self._population_plan = getattr(run_moea, "population_plan", None)
        if self._population_plan is not None:
            if (
                self._population_plan.split not in {"train", "synthetic"}
                or getattr(run_moea, "search_split", None)
                != self._population_plan.split
            ):
                raise ValueError("LLaMEA population plan must match the training split")
            if self._population_plan.seed != context.seed or set(
                self._population_plan.cohorts
            ) != set(context.instance_ids):
                raise ValueError(
                    "initial population plan does not match LLaMEA context"
                )
        self._ledger = HistoricalRankingLedger(context)
        self._ranking_snapshot: RankingSnapshot | None = None
        self._candidate_fingerprints: dict[str, str] = {}
        self._active_cohort: tuple[str, ...] = ()
        self._evaluations_by_candidate: dict[str, int] = {}
        self._initial_populations: dict[str, InitialPopulationSnapshot] = {}
        self._legacy_initial_population_evidence_unavailable = False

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
        prepared_initial = self._validate_initial_populations(results)
        snapshot = self._ledger.publish(results, ids)
        self._candidate_fingerprints.update(
            {subject.candidate_id: subject.candidate_fingerprint for subject in cohort}
        )
        self._evaluations_by_candidate.update(
            {result.candidate_id: result.evaluations for result in results}
        )
        self._initial_populations.update(prepared_initial)
        self._ranking_snapshot = snapshot
        self._active_cohort = ids
        return tuple(snapshot.fitness[candidate_id] for candidate_id in ids)

    def _validate_initial_populations(
        self, results: tuple[EvaluationResult, ...]
    ) -> dict[str, InitialPopulationSnapshot]:
        prepared: dict[str, InitialPopulationSnapshot] = {}
        for result in results:
            snapshots = result.initial_populations
            if snapshots is None or set(snapshots) != set(self._context.instance_ids):
                raise ValueError("LLaMEA initial populations are incomplete")
            for instance, snapshot in snapshots.items():
                if self._population_plan is not None:
                    planned = self._population_plan.cohorts[instance].decisions
                    if not np.array_equal(snapshot.population, planned):
                        raise ValueError(
                            "MOEA initial population differs from plan for "
                            f"{instance!r}"
                        )
                existing = self._initial_populations.get(instance)
                pending = prepared.setdefault(instance, snapshot)
                if pending.content_sha256 != snapshot.content_sha256:
                    raise ValueError(
                        f"candidates disagree on initial population for {instance!r}"
                    )
                if (
                    not self._legacy_initial_population_evidence_unavailable
                    and existing is not None
                    and existing.content_sha256 != snapshot.content_sha256
                ):
                    raise ValueError(
                        f"initial population changed for instance {instance!r}"
                    )
        if results and set(prepared) != set(self._context.instance_ids):
            raise ValueError("LLaMEA initial populations are incomplete")
        return prepared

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

    @property
    def objective_evaluations(self) -> int:
        """Number of objective evaluations reported by all completed MOEAs."""
        return sum(self._evaluations_by_candidate.values())

    @property
    def initial_populations(self) -> Mapping[str, InitialPopulationSnapshot]:
        """Return immutable snapshots known for each evaluation instance."""
        return MappingProxyType(dict(self._initial_populations))

    def snapshot_state(self) -> Mapping[str, object]:
        """Return archive fronts for checkpoint/replay without executable objects."""
        return snapshot_evaluator_state(
            self._context,
            self._ledger,
            self._candidate_fingerprints,
            self._active_cohort,
            self._evaluations_by_candidate,
            self._initial_populations,
            self._legacy_initial_population_evidence_unavailable,
            getattr(self._run_moea, "population_plan_id", None),
        )

    def restore_state(self, state: Mapping[str, object]) -> None:
        """Restore archives only when their context and schema are exact."""
        restored = restore_evaluator_state(self._context, state)
        if restored.population_plan_id != getattr(
            self._run_moea, "population_plan_id", None
        ):
            raise ValueError("LLaMEA checkpoint population plan does not match")
        if self._population_plan is not None:
            _validate_plan_snapshots(
                self._population_plan.cohorts,
                restored.initial_populations,
            )
        self._ledger = restored.ledger
        self._candidate_fingerprints = restored.fingerprints
        self._active_cohort = restored.active_cohort
        self._ranking_snapshot = restored.ranking_snapshot
        self._evaluations_by_candidate = restored.evaluations_by_candidate
        self._initial_populations = restored.initial_populations
        self._legacy_initial_population_evidence_unavailable = (
            restored.legacy_initial_population_evidence_unavailable
        )

    def validate_search_checkpoint(
        self,
        state: Mapping[str, object],
        candidate_fingerprints: Mapping[str, str],
        active_cohort: tuple[str, ...],
        incumbent_id: str,
        incumbent_score: float,
    ) -> None:
        """Validate cross-component checkpoint invariants without mutation."""
        restored = restore_evaluator_state(self._context, state)
        if restored.population_plan_id != getattr(
            self._run_moea, "population_plan_id", None
        ):
            raise ValueError("LLaMEA checkpoint population plan does not match")
        if self._population_plan is not None:
            _validate_plan_snapshots(
                self._population_plan.cohorts,
                restored.initial_populations,
            )
        validate_search_checkpoint(
            restored,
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
) -> PermutationCohortEvaluator[Candidate]:
    """Build the stateful evaluator used by LLaMEA and other cohort searches."""
    return PermutationCohortEvaluator(parse, instances, context, run_moea)


def _validate_plan_snapshots(
    plan_cohorts: Mapping[str, InitialPopulationCohort],
    snapshots: Mapping[str, InitialPopulationSnapshot],
) -> None:
    if set(plan_cohorts) != set(snapshots):
        raise ValueError("checkpoint initial populations do not match the plan")
    for instance_id, cohort in plan_cohorts.items():
        if not np.array_equal(snapshots[instance_id].population, cohort.decisions):
            raise ValueError("checkpoint initial population plan identity changed")
