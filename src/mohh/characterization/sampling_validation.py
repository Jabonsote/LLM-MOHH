"""Validation for persisted grammar-sampling observations."""


def validate_payload(payload: dict[str, object]) -> None:
    """Validate the complete sampling artifact before publication or use."""
    if payload.get("schema_version") != 1:
        raise ValueError("unsupported sampling payload schema")
    required = {
        "schema_version",
        "grammar_id",
        "seed",
        "genome_length",
        "codon_values",
        "summary",
        "observations",
    }
    if set(payload) != required:
        raise ValueError("sampling payload has an invalid structure")
    if not isinstance(payload["grammar_id"], str) or not payload["grammar_id"].strip():
        raise ValueError("sampling grammar identity is invalid")
    seed, genome_length, codon_values = (
        payload["seed"],
        payload["genome_length"],
        payload["codon_values"],
    )
    if (
        type(seed) is not int
        or seed < 0
        or type(genome_length) is not int
        or genome_length < 1
        or type(codon_values) is not int
        or codon_values < 1
    ):
        raise ValueError("sampling configuration is invalid")
    summary, observations = payload["summary"], payload["observations"]
    if not isinstance(summary, dict) or not isinstance(observations, list):
        raise ValueError("sampling payload values are invalid")
    _validate_summary(summary, len(observations))
    fields = {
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
    for observation in observations:
        if not isinstance(observation, dict) or set(observation) != fields:
            raise ValueError("sampling observation is invalid")
        _validate_observation(observation, genome_length)


def _validate_summary(summary: dict[str, object], attempts: int) -> None:
    fields = {
        "attempts",
        "valid",
        "invalid",
        "unique_genomes",
        "unique_phenotypes",
        "failure_counts",
    }
    if set(summary) != fields or summary["attempts"] != attempts:
        raise ValueError("sampling summary is inconsistent")
    counters = {
        field: _counter(summary[field]) for field in fields - {"failure_counts"}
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
    failure_values = {key: _counter(value) for key, value in failures.items()}
    if sum(failure_values.values()) != counters["invalid"]:
        raise ValueError("sampling failure counts are inconsistent")


def _validate_observation(observation: dict[str, object], genome_length: int) -> None:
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


def _observation_counters(observation: dict[str, object]) -> dict[str, int]:
    return {
        field: _counter(observation[field])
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


def _counter(value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("sampling observation counters are invalid")
    return value
