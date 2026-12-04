"""Immutable models for grammar sampling observations."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, TypeAlias

from mohh.grammar.mapper import MappingResult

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
        object.__setattr__(
            self, "failure_counts", MappingProxyType(dict(self.failure_counts))
        )
