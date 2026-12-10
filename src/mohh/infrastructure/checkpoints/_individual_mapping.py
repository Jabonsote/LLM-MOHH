"""Validation and reconstruction of checkpointed mapping payloads."""

from typing import Any

from mohh.grammar.mapper import MappingResult

from .values import ints, nonnegative_int, strings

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

_INTEGER_FIELDS = {
    "used_codons",
    "codon_cursor",
    "expansions",
    "nodes",
    "wraps",
    "depth",
}


def mapping_fields() -> set[str]:
    """Return exact checkpoint mapping payload keys."""
    return set(_MAPPING_FIELDS)


def valid_mapping_payload(value: dict[str, Any], genome: list[Any]) -> bool:
    """Check scalar bounds and invalid/phenotype consistency for a mapping."""
    positions = value["unique_codon_positions_used"]
    if (
        not ints(positions)
        or positions != sorted(set(positions))
        or any(position >= len(genome) for position in positions)
        or len(positions) > value["used_codons"]
        or value["used_codons"] > value["expansions"]
        or not nonnegative_int(value["codon_cursor"])
        or value["codon_cursor"] > len(genome)
        or not ints(value["genome"])
        or value["genome"] != genome
        or not all(nonnegative_int(value[field]) for field in _INTEGER_FIELDS)
        or not isinstance(value["invalid"], bool)
        or not _consistent_status(value)
    ):
        return False
    phenotype = value["phenotype"]
    return strings(phenotype) or phenotype is None


def build_mapping_result(mapping: dict[str, Any]) -> MappingResult:
    """Reconstruct MappingResult from a validated checkpoint mapping payload."""
    phenotype = mapping["phenotype"]
    return MappingResult(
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


def _consistent_status(value: dict[str, Any]) -> bool:
    phenotype = value["phenotype"]
    failure_reason = value["failure_reason"]
    return (not value["invalid"] and strings(phenotype) and failure_reason is None) or (
        value["invalid"]
        and phenotype is None
        and isinstance(failure_reason, str)
        and bool(failure_reason)
    )
