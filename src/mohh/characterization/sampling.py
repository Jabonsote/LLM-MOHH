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
    if payload.get("schema_version") != 1:
        raise ValueError("unsupported sampling payload schema")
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
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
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
    return payload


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
