"""Summary and observation validators for persisted grammar-sampling artifacts."""

from typing import Any

SUMMARY_FIELDS = {
    "attempts",
    "valid",
    "invalid",
    "unique_genomes",
    "unique_phenotypes",
    "failure_counts",
}

OBSERVATION_FIELDS = {
    "genome",
    "phenotype",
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


def validate_counter(value: object) -> int:
    """Require a non-negative integer counter."""
    if type(value) is not int or value < 0:
        raise ValueError("sampling observation counters are invalid")
    return value


def validate_summary(summary: dict[str, object], attempts: int) -> None:
    """Require internally consistent summary counts and failure breakdown."""
    if set(summary) != SUMMARY_FIELDS or summary["attempts"] != attempts:
        raise ValueError("sampling summary is inconsistent")
    counters = {
        field: validate_counter(summary[field])
        for field in SUMMARY_FIELDS - {"failure_counts"}
    }
    if counters["attempts"] != attempts:
        raise ValueError("sampling summary is inconsistent")
    failures = summary["failure_counts"]
    if counters["valid"] + counters["invalid"] != attempts or not isinstance(
        failures, dict
    ):
        raise ValueError("sampling summary counts are inconsistent")
    if any(not isinstance(key, str) for key in failures):
        raise ValueError("sampling failure counts are inconsistent")
    failure_values = {key: validate_counter(value) for key, value in failures.items()}
    if sum(failure_values.values()) != counters["invalid"]:
        raise ValueError("sampling failure counts are inconsistent")


def validate_observation(
    observation: dict[str, object], genome_length: int
) -> None:
    """Validate one grammar-sampling observation record."""
    genome = observation["genome"]
    positions = observation["unique_codon_positions_used"]
    phenotype = observation["phenotype"]
    _validate_observation_values(genome, positions, phenotype, genome_length)
    assert isinstance(genome, list)
    assert isinstance(positions, list)
    counters = _observation_counters(observation)
    _validate_observation_counters(counters, len(genome), len(positions))
    _validate_observation_status(
        observation["invalid"], observation["failure_reason"], phenotype
    )


def _validate_observation_values(
    genome: object, positions: object, phenotype: object, genome_length: int
) -> None:
    if not isinstance(genome, list) or len(genome) != genome_length:
        raise ValueError("sampling observation values are invalid")
    if any(type(value) is not int for value in genome):
        raise ValueError("sampling observation values are invalid")
    if (
        not isinstance(positions, list)
        or any(
            type(value) is not int or value < 0 or value >= len(genome)
            for value in positions
        )
        or positions != sorted(set(positions))
    ):
        raise ValueError("sampling observation values are invalid")
    if phenotype is not None and (
        not isinstance(phenotype, list)
        or not all(isinstance(value, str) for value in phenotype)
    ):
        raise ValueError("sampling observation values are invalid")


def _observation_counters(observation: dict[str, Any]) -> dict[str, int]:
    return {
        field: validate_counter(observation[field])
        for field in (
            "used_codons",
            "codon_cursor",
            "expansions",
            "nodes",
            "wraps",
            "depth",
        )
    }


def _validate_observation_counters(
    counters: dict[str, int], genome_length: int, position_count: int
) -> None:
    if (
        counters["codon_cursor"] > genome_length
        or counters["used_codons"] < position_count
        or counters["used_codons"] > counters["expansions"]
    ):
        raise ValueError("sampling observation counters are inconsistent")


def _validate_observation_status(
    invalid: object, reason: object, phenotype: object
) -> None:
    if (
        not isinstance(invalid, bool)
        or (
            invalid
            and (phenotype is not None or not isinstance(reason, str) or not reason)
        )
        or (not invalid and (phenotype is None or reason is not None))
    ):
        raise ValueError("sampling observation status is inconsistent")
