"""Independent, immutable reporting archive for GE search runs.

The archive is deliberately outside the evolutionary state.  It records all
observed candidates and publishes a top-k view after each ranked cohort, but
it is never consulted by parent selection, replacement, or resume.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mohh.core.storage import write_new_text
from mohh.evaluation import EvaluationContext
from mohh.evaluation.contracts import CandidateInstanceResult
from mohh.infrastructure.ge_permutation_artifact import GEPermutationArtifact
from mohh.ranking import RankingSnapshot
from mohh.search.ge.core import Individual


class GEExternalArchive:
    """Persist every observed candidate and immutable top-k snapshots."""

    def __init__(
        self,
        directory: Path,
        *,
        size: int = 15,
        seed: int,
        generations: int,
    ) -> None:
        if type(size) is not int or size < 1:
            raise ValueError("archive size must be positive")
        if type(seed) is not int or seed < 0:
            raise ValueError("archive seed must be non-negative")
        if type(generations) is not int or generations < 0:
            raise ValueError("archive generations must be non-negative")
        self.directory = directory
        self.size = size
        self.seed = seed
        self.generations = generations
        (directory / "records").mkdir(parents=True, exist_ok=True)
        self._recorded: set[str] = set()
        self._finalist_ids: set[str] = set()
        self._phenotypes: dict[str, tuple[str, ...]] = {}

    @property
    def finalist_ids(self) -> tuple[str, ...]:
        """Candidates retained for the post-search common ranking."""
        return tuple(sorted(self._finalist_ids))

    @property
    def selection_ids(self) -> tuple[str, ...]:
        """Finalists deduplicated by content-addressed operator artifact."""
        selected: dict[str, str] = {}
        for candidate_id in self.finalist_ids:
            phenotype = self._phenotypes.get(candidate_id, ())
            digest = (
                GEPermutationArtifact.create(tuple(phenotype)).artifact_sha256
                if phenotype
                else f"invalid:{candidate_id}"
            )
            previous = selected.get(digest)
            if previous is None or candidate_id < previous:
                selected[digest] = candidate_id
        return tuple(sorted(selected.values()))

    def update(
        self,
        generation: int,
        cohort: tuple[Individual, ...],
        ranking: RankingSnapshot,
        instance_results: Mapping[str, Mapping[str, CandidateInstanceResult]],
        objective_evaluations: int,
        context: EvaluationContext,
    ) -> None:
        """Record the cohort, then publish the current global top-k view."""
        if generation < 0 or generation > self.generations:
            raise ValueError("archive generation is outside the configured budget")
        if type(objective_evaluations) is not int or objective_evaluations < 0:
            raise ValueError("objective evaluations must be non-negative")
        for individual in cohort:
            if individual.candidate_id not in ranking.fitness:
                raise ValueError("archive cohort is missing ranking values")
            self._record_candidate(
                generation,
                individual,
                ranking,
                instance_results,
                objective_evaluations,
                context,
            )

        ordered = sorted(
            (item.candidate_id for item in cohort),
            key=lambda candidate_id: (
                ranking.fitness[candidate_id],
                candidate_id,
            ),
        )[: self.size]
        self._finalist_ids.update(ordered)
        payload = {
            "schema": "ge-external-archive-1",
            "generation": generation,
            "seed": self.seed,
            "configured_generations": self.generations,
            "archive_size": self.size,
            "ranking_indicator": ranking.indicator,
            "ranking_snapshot_id": ranking.snapshot_id,
            "evaluation_context": _context_payload(context),
            "objective_evaluations": objective_evaluations,
            "candidate_ids": ordered,
            "entries": [
                {
                    "candidate_id": candidate_id,
                    "fitness": ranking.fitness[candidate_id],
                    "rank": ranking.ranks[candidate_id],
                    "indicator_value": ranking.indicator_values[candidate_id],
                    "instance_indicator_values": {
                        instance: values[candidate_id]
                        for instance, values in (
                            ranking.instance_indicator_values.items()
                        )
                        if candidate_id in values
                    },
                    "instance_ranks": {
                        instance: values[candidate_id]
                        for instance, values in ranking.instance_ranks.items()
                        if candidate_id in values
                    },
                }
                for candidate_id in ordered
            ],
        }
        path = self.directory / f"generation-{generation:04d}-top{self.size}.json"
        write_new_text(path, json.dumps(payload, indent=2, allow_nan=False) + "\n")
        if generation == self.generations:
            write_new_text(
                self.directory / f"final-top{self.size}.json",
                json.dumps(payload, indent=2, allow_nan=False) + "\n",
            )

    def publish_final_ranking(
        self, ranking: RankingSnapshot, context: EvaluationContext
    ) -> None:
        """Persist the common ranking of the frozen historical finalist set."""
        expected = set(self.selection_ids)
        if set(ranking.candidate_ids) != expected:
            raise ValueError("final ranking does not match retained finalists")
        payload = {
            "schema": "ge-historical-final-ranking-1",
            "seed": self.seed,
            "configured_generations": self.generations,
            "selection": "top-k-per-generation",
            "top_k": self.size,
            "evaluation_context": _context_payload(context),
            "ranking_snapshot_id": ranking.snapshot_id,
            "candidate_ids": list(ranking.candidate_ids),
            "ranks": dict(ranking.ranks),
            "fitness": dict(ranking.fitness),
            "instance_ranks": {
                instance: dict(values)
                for instance, values in ranking.instance_ranks.items()
            },
            "instance_hypervolumes": {
                instance: dict(values)
                for instance, values in ranking.instance_indicator_values.items()
            },
            "instance_nadirs": {
                instance: values.tolist()
                for instance, values in ranking.instance_nadirs.items()
            },
            "reference": "1.1 x nadir(CNDF(finalists))",
            "fronts_reused": True,
            "reevaluation": False,
        }
        write_new_text(
            self.directory / "historical-final-ranking.json",
            json.dumps(payload, indent=2, allow_nan=False) + "\n",
        )

    def representative_artifacts(
        self, ranking: RankingSnapshot
    ) -> dict[str, tuple[str, GEPermutationArtifact]]:
        """Return Best/Middle/Worst artifacts from the frozen finalist ranking."""
        ordered = sorted(
            ranking.candidate_ids,
            key=lambda candidate: (ranking.ranks[candidate], candidate),
        )
        indices = (0, (len(ordered) - 1) // 2, len(ordered) - 1)
        result = {}
        for name, index in zip(("Best", "Middle", "Worst"), indices, strict=True):
            candidate_id = ordered[index]
            try:
                phenotype = self._phenotypes[candidate_id]
            except KeyError as error:
                raise ValueError(
                    f"historical finalist phenotype is missing: {candidate_id}"
                ) from error
            result[name] = (candidate_id, GEPermutationArtifact.create(phenotype))
        return result

    def _record_candidate(
        self,
        generation: int,
        individual: Individual,
        ranking: RankingSnapshot,
        instance_results: Mapping[str, Mapping[str, CandidateInstanceResult]],
        objective_evaluations: int,
        context: EvaluationContext,
    ) -> None:
        candidate_id = individual.candidate_id
        if candidate_id in self._recorded:
            return
        mapping = individual.mapping
        self._phenotypes[candidate_id] = tuple(mapping.phenotype or ())
        payload: dict[str, Any] = {
            "schema": "ge-external-archive-record-1",
            "candidate_id": candidate_id,
            "generation": generation,
            "generation_seen": generation,
            "seed": self.seed,
            "source": "initial" if candidate_id.startswith("initial:") else "offspring",
            "genome": list(individual.genome),
            "phenotype": list(mapping.phenotype or ()),
            "mapping": {
                "used_codons": mapping.used_codons,
                "codon_cursor": mapping.codon_cursor,
                "unique_codon_positions_used": list(
                    mapping.unique_codon_positions_used
                ),
                "expansions": mapping.expansions,
                "nodes": mapping.nodes,
                "wraps": mapping.wraps,
                "depth": mapping.depth,
                "invalid": mapping.invalid,
                "failure_reason": mapping.failure_reason,
            },
            "fitness": ranking.fitness[candidate_id],
            "rank": ranking.ranks[candidate_id],
            "ranking_indicator": ranking.indicator,
            "indicator_value": ranking.indicator_values[candidate_id],
            "evaluation_context": _context_payload(context),
            "objective_evaluations_at_observation": objective_evaluations,
            "objective_evaluations": objective_evaluations,
            "per_instance": {
                instance: {
                    "indicator_value": ranking.instance_indicator_values[instance][
                        candidate_id
                    ],
                    "rank": ranking.instance_ranks[instance][candidate_id],
                    "archive_id": ranking.instance_archive_ids[instance],
                    "nadir": ranking.instance_nadirs[instance].tolist(),
                    "solutions": _instance_solution_metadata(
                        instance_results.get(candidate_id, {}).get(instance)
                    ),
                }
                for instance in context.instance_ids
            },
        }
        records_directory = self.directory / "records" / f"generation-{generation:04d}"
        records_directory.mkdir(parents=True, exist_ok=True)
        path = records_directory / f"{candidate_id}.json"
        write_new_text(path, json.dumps(payload, indent=2, allow_nan=False) + "\n")
        self._recorded.add(candidate_id)


def _context_payload(context: EvaluationContext) -> dict[str, Any]:
    return {
        "context_id": context.context_id,
        "instance_ids": list(context.instance_ids),
        "moea_id": context.moea_id,
        "seed": context.seed,
        "budget_id": context.budget_id,
    }


def _instance_solution_metadata(
    result: CandidateInstanceResult | None,
) -> dict[str, int] | None:
    if result is None:
        return None
    return {
        "solutions": int(result.solutions.shape[0]),
        "weak_non_dominated": int(result.weak_non_dominated),
        "unique_solutions": int(result.unique_solutions),
        "strong_non_dominated": int(result.strong_non_dominated),
    }
