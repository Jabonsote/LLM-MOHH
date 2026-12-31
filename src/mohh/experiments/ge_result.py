"""Result contract for a configured GE search run."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from mohh.evaluation.contracts import (
    CandidateInstanceResult,
    InitialPopulationSnapshot,
)
from mohh.infrastructure.ge_permutation_artifact import GEPermutationArtifact
from mohh.ranking import RankingSnapshot
from mohh.search.ge import GESearchResult


class _PopulationPlanProvider(Protocol):
    @property
    def population_plan_id(self) -> str | None: ...


class _GeEvaluator(Protocol):
    @property
    def ranking_snapshot(self) -> RankingSnapshot | None: ...

    @property
    def candidate_instance_results(
        self,
    ) -> Mapping[str, Mapping[str, CandidateInstanceResult]]: ...

    @property
    def initial_populations(self) -> Mapping[str, InitialPopulationSnapshot]: ...


@dataclass(frozen=True)
class GESearchExperimentResult:
    """Search output and the cohort snapshot used for its final replacement."""

    search: GESearchResult
    selection_ranking: RankingSnapshot
    candidate_instance_results: Mapping[str, Mapping[str, CandidateInstanceResult]]
    initial_populations: Mapping[str, InitialPopulationSnapshot]
    initial_population_plan_id: str | None = None
    historical_selection_ranking: RankingSnapshot | None = None
    historical_representatives: (
        Mapping[str, tuple[str, GEPermutationArtifact]] | None
    ) = None
    moea_strategy_report: Mapping[str, object] | None = None


def _experiment_result(
    result: GESearchResult,
    evaluator: _GeEvaluator,
    run_moea: _PopulationPlanProvider,
    *,
    resumed: bool = False,
) -> GESearchExperimentResult:
    ranking = evaluator.ranking_snapshot
    if ranking is None:
        message = (
            "resumed GE completed without a ranking snapshot"
            if resumed
            else "GE completed without a ranking snapshot"
        )
        raise RuntimeError(message)
    return GESearchExperimentResult(
        result,
        ranking,
        evaluator.candidate_instance_results,
        evaluator.initial_populations,
        run_moea.population_plan_id,
    )
