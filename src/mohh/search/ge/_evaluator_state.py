"""Reconstructed evaluator state and mutable caches for the historical ranking."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from mohh.evaluation import EvaluationContext
from mohh.evaluation.contracts import (
    CandidateInstanceResult,
    InitialPopulationSnapshot,
)
from mohh.evaluation.initial_population_plan import InitialPopulationPlan
from mohh.ranking import ArchiveState, RankingSnapshot
from mohh.search.ge._evaluator_checkpoint_payload import SCHEMA
from mohh.search.ge._evaluator_plan_validation import validate_restored_population_plan
from mohh.search.ge.evaluator_checkpoint import decode_state, encode_state


@dataclass
class EvaluatorCaches:
    genomes: dict[str, tuple[int, ...]] = field(default_factory=dict)
    evaluations: dict[str, int] = field(default_factory=dict)
    instance_results: dict[str, dict[str, CandidateInstanceResult]] = field(
        default_factory=dict
    )
    initial_populations: dict[str, InitialPopulationSnapshot] = field(
        default_factory=dict
    )
    active_cohort: tuple[str, ...] = ()

    def apply(self, restored: "RestoredEvaluatorState") -> None:
        """Replace cache contents with checkpointed values."""
        self.genomes = restored.genomes
        self.evaluations = restored.evaluations
        self.instance_results = restored.instance_results
        self.initial_populations = restored.initial_populations
        self.active_cohort = restored.active_cohort

    def instance_views(self) -> Mapping[str, Mapping[str, CandidateInstanceResult]]:
        """Expose exact decision sets without leaking mutable dictionaries."""
        return MappingProxyType(
            {
                candidate: MappingProxyType(dict(instances))
                for candidate, instances in self.instance_results.items()
            }
        )


@dataclass(frozen=True)
class RestoredEvaluatorState:
    archives: dict[str, ArchiveState]
    genomes: dict[str, tuple[int, ...]]
    evaluations: dict[str, int]
    instance_results: dict[str, dict[str, CandidateInstanceResult]]
    initial_populations: dict[str, InitialPopulationSnapshot]
    active_cohort: tuple[str, ...]
    ranking: RankingSnapshot | None


def snapshot_evaluator_state(
    context: EvaluationContext,
    archives: Mapping[str, ArchiveState],
    caches: EvaluatorCaches,
    evaluation_count: int,
    population_plan_id: str | None,
    ranking_indicator: str,
) -> Mapping[str, object]:
    """Serialize ranking history without provider or executable objects."""
    return encode_state(
        context,
        archives,
        caches.genomes,
        caches.evaluations,
        evaluation_count,
        caches.active_cohort,
        caches.instance_results,
        caches.initial_populations,
        population_plan_id,
        ranking_indicator,
    )


def restore_evaluator_state(
    state: Mapping[str, object],
    context: EvaluationContext,
    expected_population_plan_id: str | None,
    population_plan: InitialPopulationPlan | None,
    expected_ranking_indicator: str,
) -> RestoredEvaluatorState:
    """Reject mismatched plans before rebuilding checkpointed evaluator state."""
    recorded_plan_id = (
        state.get("population_plan_id") if state.get("schema") == SCHEMA else None
    )
    if recorded_plan_id != expected_population_plan_id:
        raise ValueError("historical evaluator population plan does not match")
    decoded = decode_state(state, context)
    if decoded[-1] is not None and decoded[-1].indicator != expected_ranking_indicator:
        raise ValueError("historical evaluator ranking indicator does not match")
    validate_restored_population_plan(decoded[4], population_plan, decoded[1])
    return RestoredEvaluatorState(*decoded)
