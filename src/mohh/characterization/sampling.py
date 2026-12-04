"""Reproducible genotype sampling without MOEA or selection side effects."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, TypeAlias

import numpy as np

from mohh.grammar.mapper import MappingResult, map_genome
from mohh.grammar.parser import Grammar
from mohh.storage import write_new_text

Genome: TypeAlias = tuple[int, ...]


@dataclass(frozen=True)
class MappingSample:
    genome: Genome
    result: MappingResult


@dataclass(frozen=True)
class SamplingSummary:
    attempts: int
    valid: int
    invalid: int
    unique_genomes: int
    unique_phenotypes: int
    failure_counts: Mapping[str, int]

    def __post_init__(self) -> None:
        """Prevent callers from mutating published characterization data."""
        object.__setattr__(
            self, "failure_counts", MappingProxyType(dict(self.failure_counts))
        )


def sampling_payload(
    observations: tuple[MappingSample, ...],
    summary: SamplingSummary,
    *,
    grammar_id: str,
    seed: int,
    genome_length: int,
) -> dict[str, object]:
    """Build a JSON-compatible document preserving observations."""
    if not grammar_id or seed < 0 or genome_length < 1:
        raise ValueError("sampling identity and configuration are required")
    return {
        "schema_version": 1,
        "grammar_id": grammar_id,
        "seed": seed,
        "genome_length": genome_length,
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
    _validate_payload(payload)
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
    _validate_payload(payload)
    return payload


def _validate_payload(payload: dict[str, object]) -> None:
    if payload.get("schema_version") != 1:
        raise ValueError("unsupported sampling payload schema")
    required = {
        "schema_version",
        "grammar_id",
        "seed",
        "genome_length",
        "summary",
        "observations",
    }
    if set(payload) != required:
        raise ValueError("sampling payload has an invalid structure")
    if not isinstance(payload["grammar_id"], str) or not payload["grammar_id"]:
        raise ValueError("sampling grammar identity is invalid")
    seed = payload["seed"]
    genome_length = payload["genome_length"]
    if type(seed) is not int or seed < 0 or type(genome_length) is not int:
        raise ValueError("sampling configuration is invalid")
    if genome_length < 1:
        raise ValueError("sampling configuration is invalid")
    if not isinstance(payload["summary"], dict) or not isinstance(
        payload["observations"], list
    ):
        raise ValueError("sampling payload values are invalid")
    summary = payload["summary"]
    observations = payload["observations"]
    summary_fields = {
        "attempts",
        "valid",
        "invalid",
        "unique_genomes",
        "unique_phenotypes",
        "failure_counts",
    }
    if set(summary) != summary_fields or summary["attempts"] != len(observations):
        raise ValueError("sampling summary is inconsistent")
    if any(
        type(summary[field]) is not int or summary[field] < 0
        for field in summary_fields - {"failure_counts"}
    ) or not isinstance(summary["failure_counts"], dict):
        raise ValueError("sampling summary values are invalid")
    if summary["valid"] + summary["invalid"] != summary["attempts"]:
        raise ValueError("sampling summary counts are inconsistent")
    failures = summary["failure_counts"]
    if (
        any(
            not isinstance(key, str) or type(value) is not int or value < 0
            for key, value in failures.items()
        )
        or sum(failures.values()) != summary["invalid"]
    ):
        raise ValueError("sampling failure counts are inconsistent")
    observation_fields = {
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
        if not isinstance(observation, dict) or set(observation) != observation_fields:
            raise ValueError("sampling observation is invalid")
        _validate_observation(observation, genome_length)


def _validate_observation(observation: dict[str, object], genome_length: int) -> None:
    genome = observation["genome"]
    positions = observation["unique_codon_positions_used"]
    phenotype = observation["phenotype"]
    if (
        not isinstance(genome, list)
        or len(genome) != genome_length
        or any(type(value) is not int for value in genome)
        or not isinstance(positions, list)
        or any(
            type(value) is not int or value < 0 or value >= len(genome)
            for value in positions
        )
        or positions != sorted(set(positions))
        or (
            phenotype is not None
            and (
                not isinstance(phenotype, list)
                or not all(isinstance(value, str) for value in phenotype)
            )
        )
    ):
        raise ValueError("sampling observation values are invalid")
    counters = {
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
    if counters["codon_cursor"] > len(genome) or counters["used_codons"] < len(
        positions
    ):
        raise ValueError("sampling observation counters are inconsistent")
    invalid = observation["invalid"]
    reason = observation["failure_reason"]
    if (
        not isinstance(invalid, bool)
        or (invalid and (phenotype is not None or not isinstance(reason, str)))
        or (not invalid and (phenotype is None or reason is not None))
    ):
        raise ValueError("sampling observation status is inconsistent")


def _counter(value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("sampling observation counters are invalid")
    return value


def sample_genomes(
    grammar: Grammar,
    *,
    samples: int,
    genome_length: int,
    seed: int,
    max_wraps: int = 2,
    max_depth: int = 32,
    observer: Callable[[MappingSample], None] | None = None,
) -> tuple[tuple[MappingSample, ...], SamplingSummary]:
    """Sample fixed-length genomes with an RNG local to this characterization."""
    if samples < 1 or genome_length < 1:
        raise ValueError("samples and genome_length must be positive")
    rng = np.random.default_rng(seed)
    observations = tuple(
        _observe(_map_one(grammar, rng, genome_length, max_wraps, max_depth), observer)
        for _ in range(samples)
    )
    return observations, _summarize(observations)


def _map_one(
    grammar: Grammar,
    rng: np.random.Generator,
    length: int,
    max_wraps: int,
    max_depth: int,
) -> MappingSample:
    genome = tuple(int(value) for value in rng.integers(0, 256, length))
    return MappingSample(
        genome,
        map_genome(grammar, genome, max_wraps=max_wraps, max_depth=max_depth),
    )


def _summarize(observations: tuple[MappingSample, ...]) -> SamplingSummary:
    valid = [sample for sample in observations if not sample.result.invalid]
    failures: dict[str, int] = {}
    for sample in observations:
        reason = sample.result.failure_reason
        if reason is not None:
            failures[reason] = failures.get(reason, 0) + 1
    return SamplingSummary(
        attempts=len(observations),
        valid=len(valid),
        invalid=len(observations) - len(valid),
        unique_genomes=len({sample.genome for sample in observations}),
        unique_phenotypes=len({sample.result.phenotype for sample in valid}),
        failure_counts=failures,
    )


def _observe(
    sample: MappingSample, observer: Callable[[MappingSample], None] | None
) -> MappingSample:
    if observer is not None:
        observer(sample)
    return sample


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
