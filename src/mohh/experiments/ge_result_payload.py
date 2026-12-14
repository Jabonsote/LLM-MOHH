"""Build an auditable GE result summary from published scientific state."""

from typing import Any

from mohh.evaluation import EvaluationContext
from mohh.experiments.ge import GESearchExperimentResult
from mohh.infrastructure.ge_permutation_artifact import GEPermutationArtifact
from mohh.ranking import RankingSnapshot
from mohh.search.ge.configuration import GESearchConfig
from mohh.search.ge.core import Individual


def result_payload(
    experiment_id: str,
    config: dict[str, Any],
    provenance: dict[str, Any],
    experiment: GESearchExperimentResult,
    checkpoint: tuple[int, str],
) -> dict[str, Any]:
    """Serialize representative, mapping, and per-instance ranking details."""
    search = experiment.search
    ranking = experiment.selection_ranking
    context = ranking.evaluation_context
    if context is None:
        raise ValueError("ranking snapshot is missing its evaluation context")
    search_config = GESearchConfig(**config["search"])
    elite_size = search_config.effective_elite_size()
    representative_size = search_config.effective_representative_size()
    best, middle, worst = search.elite_representatives(representative_size)
    representatives = {"Best": best, "Middle": middle, "Worst": worst}
    return {
        "experiment_id": experiment_id,
        "configuration": config,
        "provenance": provenance,
        "grammar_sha256": config["grammar_sha256"],
        "checkpoint": {
            "path": f"checkpoints/generation-{checkpoint[0]:04}.json",
            "generation": checkpoint[0],
            "sha256": checkpoint[1],
        },
        "result": {
            "generations": search.generations,
            "objective_evaluations": search.objective_evaluations,
            "initial_population_plan_id": experiment.initial_population_plan_id,
            "ranking_snapshot_id": ranking.snapshot_id,
            "instance_results": _instance_results(ranking, context),
            "candidate_ids": list(ranking.candidate_ids),
            "ranks": dict(ranking.ranks),
            "fitness": dict(ranking.fitness),
            "population": [_individual_payload(item) for item in search.population],
            "representatives": {
                "elite_size": elite_size,
                "best": best.candidate_id,
                "middle": middle.candidate_id,
                "worst": worst.candidate_id,
            },
            "operator_artifacts": {
                name: _representative_artifact(item)
                for name, item in representatives.items()
            },
        },
    }


def _individual_payload(individual: Individual) -> dict[str, Any]:
    mapping = individual.mapping
    return {
        "candidate_id": individual.candidate_id,
        "genome": list(individual.genome),
        "phenotype": mapping.phenotype,
        "mapping": {
            "used_codons": mapping.used_codons,
            "codon_cursor": mapping.codon_cursor,
            "unique_codon_positions_used": list(mapping.unique_codon_positions_used),
            "expansions": mapping.expansions,
            "nodes": mapping.nodes,
            "wraps": mapping.wraps,
            "depth": mapping.depth,
            "invalid": mapping.invalid,
            "failure_reason": mapping.failure_reason,
        },
        "fitness": individual.fitness,
    }


def _representative_artifact(individual: Individual) -> dict[str, str]:
    phenotype = individual.mapping.phenotype
    if individual.mapping.invalid or phenotype is None:
        raise ValueError("GE representative must have a valid mapped phenotype")
    artifact = GEPermutationArtifact.create(phenotype)
    return {
        "candidate_id": individual.candidate_id,
        "operator_artifact_id": artifact.artifact_sha256,
    }


def _instance_results(
    ranking: RankingSnapshot, context: EvaluationContext
) -> dict[str, Any]:
    return {
        instance: {
            "archive_id": ranking.instance_archive_ids[instance],
            "seed": context.seed_for_instance(instance),
            "nadir": ranking.instance_nadirs[instance].tolist(),
            "indicator": ranking.indicator,
            "indicator_values": dict(
                ranking.instance_indicator_values[instance]
            ),
            "ranks": dict(ranking.instance_ranks[instance]),
        }
        for instance in context.instance_ids
    }
