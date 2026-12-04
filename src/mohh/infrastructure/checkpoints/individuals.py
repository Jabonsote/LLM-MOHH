"""Strict validation and reconstruction of checkpointed GE individuals."""

from math import isfinite
from typing import Any

from mohh.grammar.mapper import MappingResult
from mohh.search.ge.core import Individual
from mohh.search.ge.models import GEVariationEvent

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


def read_individual(value: Any, *, codon_values: int | None = None) -> Individual:
    if not isinstance(value, dict) or set(value) != {
        "candidate_id",
        "genome",
        "mapping",
        "fitness",
    }:
        raise ValueError("checkpoint individual is invalid")
    genome, mapping = value["genome"], value["mapping"]
    candidate_id = value["candidate_id"]
    if (
        not isinstance(candidate_id, str)
        or not candidate_id.strip()
        or not _ints(genome)
        or not isinstance(mapping, dict)
    ):
        raise ValueError("checkpoint individual values are invalid")
    if set(mapping) != _MAPPING_FIELDS or not _valid_mapping(mapping, genome):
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
    domain = codon_values if codon_values is not None else 256
    if any(item >= domain for item in genome):
        raise ValueError("checkpoint genome exceeds codon domain")
    return Individual(tuple(genome), result, fitness, domain, candidate_id)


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


def _valid_mapping(value: dict[str, Any], genome: list[Any]) -> bool:
    integer_fields = {
        "used_codons",
        "codon_cursor",
        "expansions",
        "nodes",
        "wraps",
        "depth",
    }
    positions = value["unique_codon_positions_used"]
    valid_positions = positions == sorted(set(positions)) and all(
        position < len(genome) for position in positions
    )
    phenotype = value["phenotype"]
    consistent_status = (
        not value["invalid"] and _strings(phenotype) and value["failure_reason"] is None
    ) or (
        value["invalid"]
        and phenotype is None
        and isinstance(value["failure_reason"], str)
        and bool(value["failure_reason"])
    )
    return (
        (_strings(value["phenotype"]) or value["phenotype"] is None)
        and _ints(value["genome"])
        and value["genome"] == genome
        and _ints(value["unique_codon_positions_used"])
        and valid_positions
        and len(positions) <= value["used_codons"]
        and value["used_codons"] <= value["expansions"]
        and _nonnegative_int(value["codon_cursor"])
        and value["codon_cursor"] <= len(genome)
        and all(_nonnegative_int(value[field]) for field in integer_fields)
        and isinstance(value["invalid"], bool)
        and consistent_status
    )


def _genomes(value: Any) -> bool:
    return isinstance(value, list) and all(_ints(genome) for genome in value)


def _ints(value: Any) -> bool:
    return isinstance(value, list) and all(
        isinstance(item, int) and not isinstance(item, bool) for item in value
    )


def _strings(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _nonnegative_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0
