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

    def __post_init__(self) -> None:
        if not isinstance(self.genome, tuple) or any(
            type(value) is not int for value in self.genome
        ):
            raise ValueError("sampling genome must contain integer codons")
        if not isinstance(self.result, MappingResult):
            raise ValueError("sampling result must be a MappingResult")
        if self.result.genome != self.genome:
            raise ValueError("sampling genome and mapping genome must match")


@dataclass(frozen=True)
class SamplingSummary:
    attempts: int
    valid: int
    invalid: int
    unique_genomes: int
    unique_phenotypes: int
    failure_counts: Mapping[str, int]

    def __post_init__(self) -> None:
        counters = (
            self.attempts,
            self.valid,
            self.invalid,
            self.unique_genomes,
            self.unique_phenotypes,
        )
        if any(type(value) is not int or value < 0 for value in counters):
            raise ValueError("sampling summary counters must be non-negative integers")
        if self.attempts < 1 or self.valid + self.invalid != self.attempts:
            raise ValueError("sampling summary counts are inconsistent")
        if self.unique_genomes > self.attempts or self.unique_phenotypes > self.valid:
            raise ValueError("sampling summary uniqueness counts are inconsistent")
        if (
            any(
                not isinstance(key, str)
                or not key
                or type(value) is not int
                or value < 0
                for key, value in self.failure_counts.items()
            )
            or sum(self.failure_counts.values()) != self.invalid
        ):
            raise ValueError("sampling failure counts are inconsistent")
        object.__setattr__(
            self, "failure_counts", MappingProxyType(dict(self.failure_counts))
        )
