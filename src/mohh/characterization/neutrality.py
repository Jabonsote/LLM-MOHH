"""Neutrality metrics for controlled GE genotype mutations."""

from dataclasses import dataclass

import numpy as np

from mohh.grammar.mapper import map_genome
from mohh.grammar.parser import Grammar


@dataclass(frozen=True)
class NeutralitySummary:
    attempts: int
    valid_transitions: int
    invalid_transitions: int
    phenotype_neutral: int
    phenotype_changes: int

    @property
    def neutral_rate(self) -> float:
        return self.phenotype_neutral / self.attempts if self.attempts else 0.0


def measure_neutrality(
    grammar: Grammar,
    genomes: tuple[tuple[int, ...], ...],
    *,
    mutations_per_genome: int,
    seed: int,
    max_wraps: int = 2,
    max_depth: int = 32,
) -> NeutralitySummary:
    """Measure mapped phenotype stability under one-codon mutations."""
    if (
        not genomes
        or any(
            not genome
            or any(type(value) is not int or not 0 <= value <= 255 for value in genome)
            for genome in genomes
        )
        or type(mutations_per_genome) is not int
        or mutations_per_genome < 1
        or type(seed) is not int
        or seed < 0
        or type(max_wraps) is not int
        or max_wraps < 0
        or type(max_depth) is not int
        or max_depth < 0
    ):
        raise ValueError(
            "neutrality profile is invalid and mutation budget must be positive"
        )
    rng = np.random.default_rng(seed)
    counters = [0, 0, 0, 0, 0]
    for genome in genomes:
        source = map_genome(grammar, genome, max_wraps=max_wraps, max_depth=max_depth)
        for _ in range(mutations_per_genome):
            neighbor = _mutate_one(genome, rng)
            target = map_genome(
                grammar, neighbor, max_wraps=max_wraps, max_depth=max_depth
            )
            counters[0] += 1
            if target.invalid:
                counters[2] += 1
            else:
                counters[1] += 1
                if not source.invalid and target.phenotype == source.phenotype:
                    counters[3] += 1
                else:
                    counters[4] += 1
    return NeutralitySummary(*counters)


def _mutate_one(genome: tuple[int, ...], rng: np.random.Generator) -> tuple[int, ...]:
    if not genome:
        raise ValueError("genomes must be non-empty")
    values = list(genome)
    position = int(rng.integers(0, len(values)))
    original = values[position]
    replacement = int(rng.integers(0, 256))
    values[position] = (
        replacement if replacement != original else (replacement + 1) % 256
    )
    return tuple(values)
