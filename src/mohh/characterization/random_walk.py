"""Neutral random-walk observations over bounded GE genomes."""

from dataclasses import dataclass

import numpy as np

from mohh.grammar.mapper import MappingResult, map_genome
from mohh.grammar.parser import Grammar


@dataclass(frozen=True)
class RandomWalkStep:
    index: int
    genome: tuple[int, ...]
    result: MappingResult
    hamming_from_previous: int
    hamming_from_initial: int


def random_walk(
    grammar: Grammar,
    initial_genome: tuple[int, ...],
    *,
    steps: int,
    seed: int,
    max_wraps: int = 2,
    max_depth: int = 32,
) -> tuple[RandomWalkStep, ...]:
    """Mutate one codon per step without selection or shared RNG state."""
    if (
        not initial_genome
        or any(
            type(value) is not int or not 0 <= value <= 255 for value in initial_genome
        )
        or type(steps) is not int
        or steps < 1
        or type(seed) is not int
        or seed < 0
        or type(max_wraps) is not int
        or max_wraps < 0
        or type(max_depth) is not int
        or max_depth < 0
    ):
        raise ValueError("random walk profile is invalid and steps must be positive")
    rng = np.random.default_rng(seed)
    initial = tuple(initial_genome)
    current = initial
    observations: list[RandomWalkStep] = []
    for index in range(steps + 1):
        result = map_genome(grammar, current, max_wraps=max_wraps, max_depth=max_depth)
        previous = observations[-1].genome if observations else current
        observations.append(
            RandomWalkStep(
                index,
                current,
                result,
                _hamming(current, previous),
                _hamming(current, initial),
            )
        )
        if index < steps:
            current = _mutate_one(current, rng)
    return tuple(observations)


def _mutate_one(genome: tuple[int, ...], rng: np.random.Generator) -> tuple[int, ...]:
    values = list(genome)
    index = int(rng.integers(0, len(values)))
    original = values[index]
    replacement = int(rng.integers(0, 256))
    values[index] = replacement if replacement != original else (replacement + 1) % 256
    return tuple(values)


def _hamming(first: tuple[int, ...], second: tuple[int, ...]) -> int:
    return sum(left != right for left, right in zip(first, second, strict=True))
