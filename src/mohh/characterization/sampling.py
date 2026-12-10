"""Reproducible genotype sampling without MOEA or selection side effects."""

import json
from pathlib import Path

from mohh.characterization.sampling_generation import sample_genomes
from mohh.characterization.sampling_models import MappingSample, SamplingSummary
from mohh.characterization.sampling_validation import validate_payload
from mohh.core.storage import write_new_text

__all__ = [
    "MappingSample",
    "SamplingSummary",
    "sample_genomes",
    "sampling_payload",
    "save_sampling",
    "load_sampling",
]


def sampling_payload(
    observations: tuple[MappingSample, ...],
    summary: SamplingSummary,
    *,
    grammar_id: str,
    seed: int,
    genome_length: int,
    codon_values: int = 256,
) -> dict[str, object]:
    """Build a JSON-compatible document preserving observations."""
    if (
        not isinstance(grammar_id, str)
        or not grammar_id.strip()
        or type(seed) is not int
        or seed < 0
        or type(genome_length) is not int
        or genome_length < 1
        or type(codon_values) is not int
        or codon_values < 1
    ):
        raise ValueError("sampling identity and configuration are required")
    return {
        "schema_version": 1,
        "grammar_id": grammar_id,
        "seed": seed,
        "genome_length": genome_length,
        "codon_values": codon_values,
        "summary": {
            "attempts": summary.attempts,
            "valid": summary.valid,
            "invalid": summary.invalid,
            "unique_genomes": summary.unique_genomes,
            "unique_phenotypes": summary.unique_phenotypes,
            "failure_counts": dict(summary.failure_counts),
        },
        "observations": [_observation_payload(item) for item in observations],
    }


def save_sampling(path: Path, payload: dict[str, object]) -> None:
    """Publish one sampling payload without replacing an existing artifact."""
    validate_payload(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_new_text(
        path,
        json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=True) + "\n",
    )


def load_sampling(path: Path) -> dict[str, object]:
    """Load and validate a previously published sampling payload."""
    try:
        payload = json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=_unique_pairs
        )
    except (OSError, json.JSONDecodeError, ValueError) as error:
        raise ValueError(f"cannot read sampling artifact: {path}") from error
    if not isinstance(payload, dict):
        raise ValueError("sampling payload must be an object")
    validate_payload(payload)
    return payload


def _observation_payload(sample: MappingSample) -> dict[str, object]:
    result = sample.result
    return {
        "genome": list(sample.genome),
        "phenotype": list(result.phenotype) if result.phenotype is not None else None,
        "used_codons": result.used_codons,
        "codon_cursor": result.codon_cursor,
        "unique_codon_positions_used": list(result.unique_codon_positions_used),
        "expansions": result.expansions,
        "nodes": result.nodes,
        "wraps": result.wraps,
        "depth": result.depth,
        "invalid": result.invalid,
        "failure_reason": result.failure_reason,
    }


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate sampling key: {key}")
        result[key] = value
    return result
