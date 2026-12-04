"""Small GE population operations with explicit state and RNG ownership."""

import math
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from mohh.grammar import Grammar, MappingResult, map_genome


@dataclass(frozen=True)
class Individual:
    genome: tuple[int, ...]
    mapping: MappingResult
    fitness: float | None = None
    codon_values: int = 256
    candidate_id: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.genome, tuple) or not self.genome:
            raise ValueError("individual genome must be a nonempty tuple")
        if type(self.codon_values) is not int or self.codon_values < 1:
            raise ValueError("individual codon values must be positive")
        if any(
            type(value) is not int or not 0 <= value < self.codon_values
            for value in self.genome
        ):
            raise ValueError("individual genome contains an out-of-domain codon")
        if not isinstance(self.mapping, MappingResult):
            raise ValueError("individual mapping must be a MappingResult")
        if self.mapping.genome != self.genome:
            raise ValueError("individual genome and mapping must match")
        if self.fitness is not None and (
            isinstance(self.fitness, bool)
            or not isinstance(self.fitness, (int, float))
            or not math.isfinite(float(self.fitness))
        ):
            raise ValueError("individual fitness must be finite")
        if not self.candidate_id:
            identity = ",".join(map(str, self.genome)).encode("ascii")
            object.__setattr__(
                self, "candidate_id", f"genome:{sha256(identity).hexdigest()}"
            )
        elif not isinstance(self.candidate_id, str) or not self.candidate_id.strip():
            raise ValueError("individual candidate ID must not be empty")


def initialize(
    grammar: Grammar,
    *,
    size: int,
    genome_length: int,
    rng: np.random.Generator,
    codon_values: int = 256,
) -> tuple[Individual, ...]:
    if (
        type(size) is not int
        or size < 1
        or type(genome_length) is not int
        or genome_length < 1
        or type(codon_values) is not int
        or codon_values < 1
    ):
        raise ValueError("population and genome lengths must be positive")
    genomes = (
        tuple(int(x) for x in rng.integers(0, codon_values, genome_length))
        for _ in range(size)
    )
    return tuple(
        Individual(
            genome,
            map_genome(grammar, genome),
            codon_values=codon_values,
            candidate_id=f"initial:{index}",
        )
        for index, genome in enumerate(genomes)
    )


def tournament(
    population: tuple[Individual, ...], *, size: int, rng: np.random.Generator
) -> Individual:
    if not population or type(size) is not int or size < 1 or size > len(population):
        raise ValueError("invalid tournament population or size")
    indexes = rng.choice(len(population), size=size, replace=False)
    candidates = [population[int(index)] for index in indexes]
    if any(item.fitness is None for item in candidates):
        raise ValueError("tournament requires evaluated individuals")
    return min(candidates, key=_fitness_key)


def tournament_pair(
    population: tuple[Individual, ...], *, size: int, rng: np.random.Generator
) -> tuple[Individual, Individual]:
    """Select two distinct parents using independent tournament samples."""
    first = tournament(population, size=size, rng=rng)
    remaining = tuple(
        item for item in population if item.candidate_id != first.candidate_id
    )
    second = tournament(remaining, size=min(size, len(remaining)), rng=rng)
    return first, second


def replace(
    parents: tuple[Individual, ...], children: tuple[Individual, ...]
) -> tuple[Individual, ...]:
    if len(children) > len(parents):
        raise ValueError("children cannot exceed parent population size")
    survivors = sorted(parents, key=_fitness_key)[: len(parents) - len(children)]
    return tuple(sorted((*survivors, *children), key=_fitness_key))


def _fitness_key(individual: Individual) -> float:
    if individual.fitness is None:
        raise ValueError("replacement requires evaluated individuals")
    return individual.fitness
