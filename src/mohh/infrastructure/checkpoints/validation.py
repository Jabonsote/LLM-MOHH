"""Validation and reconstruction of checkpoint state."""

from math import isfinite
from typing import Any

from mohh.grammar.mapper import MappingResult
from mohh.search.ge.core import Individual
from mohh.search.ge.models import GEVariationEvent

from .models import CheckpointIdentity, CheckpointState

_STATE_FIELDS = {
    "generation",
    "population",
    "rng_state",
    "completed_tasks",
    "pending_tasks",
    "variation_events",
}
_MAPPING_FIELDS = {
    "phenotype",
    "genome",
    "used_codons",
    "codon_cursor",
    "unique_codon_positions_used",
    "expansions",
    "nodes",
    "wraps",
    "depth",
    "invalid",
    "failure_reason",
}


def read_identity(value: Any) -> CheckpointIdentity:
    if not isinstance(value, dict) or set(value) != {
        "experiment_id",
        "protocol_version",
    }:
        raise ValueError("checkpoint identity is invalid")
    if not all(isinstance(item, str) and item for item in value.values()):
        raise ValueError("checkpoint identity values are invalid")
    return CheckpointIdentity(value["experiment_id"], value["protocol_version"])


def read_state(value: Any) -> CheckpointState:
    if not isinstance(value, dict) or set(value) != _STATE_FIELDS:
        raise ValueError("checkpoint state has an invalid structure")
    generation = value["generation"]
    if (
        not isinstance(generation, int)
        or isinstance(generation, bool)
        or generation < 0
    ):
        raise ValueError("checkpoint generation is invalid")
    tasks = (value["completed_tasks"], value["pending_tasks"])
    if not all(_tasks(items) for items in tasks) or not isinstance(
        value["rng_state"], dict
    ):
        raise ValueError("checkpoint state values are invalid")
    population = value["population"]
    if not isinstance(population, list):
        raise ValueError("checkpoint population is invalid")
    return CheckpointState(
        generation,
        tuple(read_individual(item) for item in population),
        value["rng_state"],
        tuple(tasks[0]),
        tuple(tasks[1]),
        tuple(read_event(item) for item in value["variation_events"]),
    )


def read_event(value: Any) -> GEVariationEvent:
    if not isinstance(value, dict) or set(value) != {
        "generation",
        "parent_genomes",
        "child_genomes",
    }:
        raise ValueError("checkpoint variation event is invalid")
    generation = value["generation"]
    if not _nonnegative_int(generation):
        raise ValueError("checkpoint variation generation is invalid")
    parents, children = value["parent_genomes"], value["child_genomes"]
    if not _genomes(parents) or not _genomes(children):
        raise ValueError("checkpoint variation genomes are invalid")
    return GEVariationEvent(
        generation,
        tuple(tuple(genome) for genome in parents),
        tuple(tuple(genome) for genome in children),
    )


def read_individual(value: Any) -> Individual:
    if not isinstance(value, dict) or set(value) != {"genome", "mapping", "fitness"}:
        raise ValueError("checkpoint individual is invalid")
    genome, mapping = value["genome"], value["mapping"]
    if not _ints(genome) or not isinstance(mapping, dict):
        raise ValueError("checkpoint individual values are invalid")
    if set(mapping) != _MAPPING_FIELDS or not _valid_mapping(mapping):
        raise ValueError("checkpoint individual values are invalid")
    phenotype = mapping["phenotype"]
    if phenotype is not None and not _strings(phenotype):
        raise ValueError("checkpoint phenotype is invalid")
    result = MappingResult(
        tuple(phenotype) if phenotype is not None else None,
        tuple(mapping["genome"]),
        mapping["used_codons"],
        mapping["codon_cursor"],
        tuple(mapping["unique_codon_positions_used"]),
        mapping["expansions"],
        mapping["nodes"],
        mapping["wraps"],
        mapping["depth"],
        mapping["invalid"],
        mapping["failure_reason"],
    )
    fitness = value["fitness"]
    if fitness is not None and (
        not isinstance(fitness, (int, float))
        or isinstance(fitness, bool)
        or not isfinite(float(fitness))
    ):
        raise ValueError("checkpoint fitness is invalid")
    return Individual(tuple(genome), result, fitness)


def _tasks(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _ints(value: Any) -> bool:
    return isinstance(value, list) and all(
        isinstance(item, int) and not isinstance(item, bool) for item in value
    )


def _strings(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _valid_mapping(value: dict[str, Any]) -> bool:
    integer_fields = {
        "used_codons",
        "codon_cursor",
        "expansions",
        "nodes",
        "wraps",
        "depth",
    }
    return (
        (_strings(value["phenotype"]) or value["phenotype"] is None)
        and _ints(value["genome"])
        and _ints(value["unique_codon_positions_used"])
        and all(_nonnegative_int(value[field]) for field in integer_fields)
        and isinstance(value["invalid"], bool)
        and (
            value["failure_reason"] is None or isinstance(value["failure_reason"], str)
        )
    )


def _genomes(value: Any) -> bool:
    return isinstance(value, list) and all(_ints(genome) for genome in value)


def _nonnegative_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0
