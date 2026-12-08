"""Strict validation and reconstruction of checkpointed GE individuals."""

from math import isfinite
from typing import Any

from mohh.search.ge.core import Individual
from mohh.search.ge.models import GEVariationEvent

from ._individual_mapping import (
    build_mapping_result,
    mapping_fields,
    valid_mapping_payload,
)
from .values import genomes, ints, nonnegative_int


def read_individual(value: Any, *, codon_values: int | None = None) -> Individual:
    """Reconstruct a validated checkpoint individual."""
    payload = _individual_payload(value)
    mapping = payload["mapping"]
    if set(mapping) != mapping_fields() or not valid_mapping_payload(
        mapping, payload["genome"]
    ):
        raise ValueError("checkpoint individual values are invalid")
    fitness = _fitness(payload["fitness"])
    domain = codon_values if codon_values is not None else 256
    if any(item >= domain for item in payload["genome"]):
        raise ValueError("checkpoint genome exceeds codon domain")
    return Individual(
        tuple(payload["genome"]),
        build_mapping_result(mapping),
        fitness,
        domain,
        payload["candidate_id"],
    )


def read_event(value: Any) -> GEVariationEvent:
    """Reconstruct a validated checkpoint variation event."""
    if not isinstance(value, dict) or set(value) != {
        "generation",
        "parent_genomes",
        "child_genomes",
    }:
        raise ValueError("checkpoint variation event is invalid")
    generation = value["generation"]
    if not nonnegative_int(generation):
        raise ValueError("checkpoint variation generation is invalid")
    parents, children = value["parent_genomes"], value["child_genomes"]
    if not genomes(parents) or not genomes(children):
        raise ValueError("checkpoint variation genomes are invalid")
    return GEVariationEvent(
        generation,
        tuple(tuple(genome) for genome in parents),
        tuple(tuple(genome) for genome in children),
    )


def _individual_payload(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != {
        "candidate_id",
        "genome",
        "mapping",
        "fitness",
    }:
        raise ValueError("checkpoint individual is invalid")
    candidate_id = value["candidate_id"]
    genome = value["genome"]
    if (
        not isinstance(candidate_id, str)
        or not candidate_id.strip()
        or not ints(genome)
        or not isinstance(value["mapping"], dict)
    ):
        raise ValueError("checkpoint individual values are invalid")
    return value


def _fitness(fitness: Any) -> float | None:
    if fitness is not None and (
        not isinstance(fitness, (int, float))
        or isinstance(fitness, bool)
        or not isfinite(float(fitness))
    ):
        raise ValueError("checkpoint fitness is invalid")
    return fitness
