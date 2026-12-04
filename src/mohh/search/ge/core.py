"""Small GE population operations with explicit state and RNG ownership."""

from dataclasses import dataclass

import numpy as np

from mohh.grammar import Grammar, MappingResult, map_genome


@dataclass(frozen=True)
class Individual:
    genome: tuple[int, ...]
    mapping: MappingResult
    fitness: float | None = None


def initialize(
    grammar: Grammar, *, size: int, genome_length: int, rng: np.random.Generator
) -> tuple[Individual, ...]:
    if size < 1 or genome_length < 1:
        raise ValueError("population and genome lengths must be positive")
    return tuple(
        Individual(genome, map_genome(grammar, genome))
        for genome in (
            tuple(int(x) for x in rng.integers(0, 256, genome_length))
            for _ in range(size)
        )
    )


def tournament(
    population: tuple[Individual, ...], *, size: int, rng: np.random.Generator
) -> Individual:
    if not population or size < 1 or size > len(population):
        raise ValueError("invalid tournament population or size")
    indexes = rng.choice(len(population), size=size, replace=False)
    candidates = [population[int(index)] for index in indexes]
    if any(item.fitness is None for item in candidates):
        raise ValueError("tournament requires evaluated individuals")
    return min(candidates, key=_fitness_key)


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
