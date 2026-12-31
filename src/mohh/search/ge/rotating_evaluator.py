"""Evaluator for the optional rotating-MOEA robust GE strategy."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import cast

from mohh.configuration.moea_strategy import MoeaStrategyConfig
from mohh.evaluation.contracts import (
    CandidateInstanceResult,
    EvaluationContext,
    EvaluationResult,
    InitialPopulationSnapshot,
)
from mohh.evaluation.permutation import MoeaRunner
from mohh.experiments.moea_runner import ConfiguredMoeaRunner
from mohh.operators.primitives import PrimitiveRegistry
from mohh.problems.contracts import Problem
from mohh.ranking import RankingSnapshot
from mohh.ranking.positions import ascending_positions
from mohh.search.ge.core import Individual
from mohh.search.ge.historical_evaluator import HistoricalPermutationEvaluator
from mohh.search.ge.random_block_runner import RandomBlockMoeaRunner


class RotatingHistoricalPermutationEvaluator:
    """Keep an independent historical ledger for every MOEA in the cycle."""

    def __init__(
        self,
        instances: Mapping[str, Problem],
        context: EvaluationContext,
        runners: Mapping[str, ConfiguredMoeaRunner],
        *,
        registry: PrimitiveRegistry | None = None,
        workers: int = 0,
        on_candidate: Callable[[object, EvaluationResult, float | None], None]
        | None = None,
        progress_path: str | Path | None = None,
        strategy: MoeaStrategyConfig,
        block_runner: RandomBlockMoeaRunner | None = None,
    ) -> None:
        self._strategy = strategy
        self._generation = 0
        self._evaluators = {
            name: HistoricalPermutationEvaluator(
                instances,
                context,
                runner,
                registry,
                workers,
                on_candidate=on_candidate,
                progress_path=progress_path,
            )
            for name, runner in runners.items()
        }
        self._block_evaluator = None
        if block_runner is not None:
            self._block_evaluator = HistoricalPermutationEvaluator(
                instances,
                context,
                cast(MoeaRunner, block_runner),
                registry,
                workers,
                on_candidate=on_candidate,
                progress_path=progress_path,
            )
        if set(self._evaluators) != {item.name for item in strategy.cycle}:
            raise ValueError("rotating evaluator runners do not match the strategy")
        self._report: dict[str, object] | None = None

    @property
    def active_name(self) -> str:
        return self._strategy.for_generation(self._generation).name

    @property
    def active_evaluator(self) -> HistoricalPermutationEvaluator:
        return self._evaluators[self.active_name]

    @property
    def _working_evaluator(self) -> HistoricalPermutationEvaluator:
        return self._block_evaluator or self.active_evaluator

    @property
    def population_plan_id(self) -> str | None:
        return getattr(self.active_evaluator, "_population_plan_id", None)

    def set_generation(self, generation: int) -> None:
        if type(generation) is not int or generation < 0:
            raise ValueError("generation must be a non-negative integer")
        self._generation = generation

    def __call__(self, population: tuple[Individual, ...]) -> tuple[float, ...]:
        return self._working_evaluator(population)

    def refresh(self, population: tuple[Individual, ...]) -> tuple[float, ...]:
        return self._working_evaluator.refresh(population)

    def refresh_progress_snapshot(self) -> Path | None:
        return self._working_evaluator.refresh_progress_snapshot()

    @property
    def evaluation_count(self) -> int:
        return self._working_evaluator.evaluation_count

    @property
    def objective_evaluations(self) -> int:
        return self.evaluation_count

    @property
    def ranking_snapshot(self) -> RankingSnapshot | None:
        return self._working_evaluator.ranking_snapshot

    def rank_all_candidates(self) -> RankingSnapshot:
        return self._working_evaluator.rank_all_candidates()

    def rank_candidates(self, candidate_ids: tuple[str, ...]) -> RankingSnapshot:
        return self._working_evaluator.rank_candidates(candidate_ids)

    @property
    def candidate_instance_results(
        self,
    ) -> Mapping[str, Mapping[str, CandidateInstanceResult]]:
        return self._working_evaluator.candidate_instance_results

    @property
    def initial_populations(self) -> Mapping[str, InitialPopulationSnapshot]:
        return self._working_evaluator.initial_populations

    @property
    def strategy_report(self) -> Mapping[str, object] | None:
        return None if self._report is None else MappingProxyType(dict(self._report))

    def finalize_robust(
        self, population: tuple[Individual, ...]
    ) -> tuple[tuple[Individual, ...], RankingSnapshot]:
        """Evaluate finalists under every MOEA and select one robust operator."""
        candidate_ids = tuple(item.candidate_id for item in population)
        rankings = {}
        for name, evaluator in self._evaluators.items():
            evaluator(population)
            rankings[name] = evaluator.rank_candidates(candidate_ids)
        mean_rank = {
            candidate: sum(rank.ranks[candidate] for rank in rankings.values())
            / len(rankings)
            for candidate in candidate_ids
        }
        ordered_ranks = ascending_positions(
            tuple(mean_rank[item] for item in candidate_ids)
        )
        robust_ranks = dict(zip(candidate_ids, ordered_ranks, strict=True))
        active = rankings[self.active_name]
        robust = replace(
            active,
            protocol_version="search-robust-moea-1",
            indicator="robust_mean_rank",
            ranks=robust_ranks,
            fitness=mean_rank,
            hypervolumes=mean_rank,
            indicator_values=mean_rank,
        )
        by_moea = {
            name: {
                "ranks": dict(rank.ranks),
                "fitness": dict(rank.fitness),
                "ranking_snapshot_id": rank.snapshot_id,
            }
            for name, rank in rankings.items()
        }
        self._report = {
            "schema": "ge-rotating-moea-robust-1",
            "strategy": self._strategy.to_mapping(),
            "final_generation": self._generation,
            "selection": "minimum_mean_rank_across_moeas",
            "global": {"ranks": robust_ranks, "fitness": mean_rank},
            "by_moea": by_moea,
            "orders": dict(
                getattr(getattr(self._block_evaluator, "_run_moea", None), "orders", {})
            )
            if self._block_evaluator is not None
            else {},
        }
        updated = tuple(
            replace(item, fitness=mean_rank[item.candidate_id]) for item in population
        )
        return (
            tuple(sorted(updated, key=lambda item: (item.fitness, item.candidate_id))),
            robust,
        )

    def snapshot_state(self) -> Mapping[str, object]:
        states = (
            {"blocks": self._block_evaluator.snapshot_state()}
            if self._block_evaluator is not None
            else {
                name: evaluator.snapshot_state()
                for name, evaluator in self._evaluators.items()
                if evaluator.evaluation_count > 0
            }
        )
        return {
            "schema": (
                "ge-rotating-moea-evaluator-v2"
                if self._block_evaluator is not None
                else "ge-rotating-moea-evaluator-v1"
            ),
            "strategy": self._strategy.to_mapping(),
            "generation": self._generation,
            "states": states,
        }

    def restore_state(self, state: Mapping[str, object]) -> None:
        if state.get("schema") not in {
            "ge-rotating-moea-evaluator-v1",
            "ge-rotating-moea-evaluator-v2",
        }:
            raise ValueError("rotating evaluator checkpoint schema does not match")
        if state.get("strategy") != self._strategy.to_mapping():
            raise ValueError("rotating evaluator strategy does not match")
        generation = state.get("generation")
        states = state.get("states")
        if (
            type(generation) is not int
            or generation < 0
            or not isinstance(states, Mapping)
        ):
            raise ValueError("rotating evaluator checkpoint is invalid")
        if state.get("schema") == "ge-rotating-moea-evaluator-v2":
            saved = states.get("blocks")
            if self._block_evaluator is None or not isinstance(saved, Mapping):
                raise ValueError("rotating evaluator checkpoint lacks block state")
            self._block_evaluator.restore_state(saved)
        else:
            for name, saved in states.items():
                if name not in self._evaluators or not isinstance(saved, Mapping):
                    raise ValueError(
                        "rotating evaluator checkpoint contains an unknown MOEA"
                    )
                self._evaluators[name].restore_state(saved)
        self._generation = generation
