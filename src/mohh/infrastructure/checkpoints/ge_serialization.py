"""JSON serialization of GE checkpoint documents."""

from typing import Any

from mohh.search.ge.models import GESearchConfig

from .codec import json_value
from .models import CheckpointIdentity, CheckpointState


def _payload(identity: CheckpointIdentity, state: CheckpointState) -> dict[str, Any]:
    if state.generation < 0:
        raise ValueError("checkpoint generation must be non-negative")
    return {
        "schema": "ge-checkpoint-14",
        "identity": {
            "experiment_id": identity.experiment_id,
            "protocol_version": identity.protocol_version,
        },
        "state": {
            "generation": state.generation,
            "evaluations": state.evaluations,
            "population": [_serialize_individual(item) for item in state.population],
            "rng_state": json_value(state.rng_state),
            "completed_tasks": list(state.completed_tasks),
            "pending_tasks": list(state.pending_tasks),
            "seed": state.seed,
            "codon_values": state.codon_values,
            "search_config": _serialize_search_config(state.search_config),
            "grammar_fingerprint": state.grammar_fingerprint,
            "evaluation_state": json_value(state.evaluation_state),
            "variation_events": [
                {
                    "generation": event.generation,
                    "parent_genomes": [list(genome) for genome in event.parent_genomes],
                    "child_genomes": [list(genome) for genome in event.child_genomes],
                }
                for event in state.variation_events
            ],
        },
    }


def _serialize_search_config(config: GESearchConfig | None) -> dict[str, Any] | None:
    if config is None:
        return None
    return {
        "population_size": config.population_size,
        "genome_length": config.genome_length,
        "generations": config.generations,
        "tournament_size": config.tournament_size,
        "offspring_size": config.offspring_size,
        "crossover_probability": config.crossover_probability,
        "mutation_probability": config.mutation_probability,
        "codon_values": config.codon_values,
        "rejection_attempt_factor": config.rejection_attempt_factor,
        "reject_duplicate_phenotypes": config.reject_duplicate_phenotypes,
        "variation_profile": config.variation_profile,
    }


def _serialize_individual(individual: Any) -> dict[str, Any]:
    mapping = individual.mapping
    return {
        "candidate_id": individual.candidate_id,
        "genome": list(individual.genome),
        "mapping": {
            "phenotype": list(mapping.phenotype)
            if mapping.phenotype is not None
            else None,
            "genome": list(mapping.genome),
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
