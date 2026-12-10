"""Validation for persisted grammar-sampling observations."""

from mohh.characterization._sampling_validation_helpers import (
    OBSERVATION_FIELDS,
    validate_observation,
    validate_summary,
)

PAYLOAD_FIELDS = {
    "schema_version",
    "grammar_id",
    "seed",
    "genome_length",
    "codon_values",
    "summary",
    "observations",
}


def validate_payload(payload: dict[str, object]) -> None:
    """Validate the complete sampling artifact before publication or use."""
    if payload.get("schema_version") != 1:
        raise ValueError("unsupported sampling payload schema")
    if set(payload) != PAYLOAD_FIELDS:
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
    validate_summary(summary, len(observations))
    for observation in observations:
        if not isinstance(observation, dict) or set(observation) != OBSERVATION_FIELDS:
            raise ValueError("sampling observation is invalid")
        validate_observation(observation, genome_length)
