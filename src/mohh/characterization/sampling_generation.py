"""Deterministic genotype sampling independent of persistence."""

from collections.abc import Callable

import numpy as np

from mohh.grammar import Grammar, map_genome

from .sampling_models import MappingSample, SamplingSummary


def sample_genomes(
    grammar: Grammar,
    *,
    samples: int,
    genome_length: int,
    seed: int,
    max_wraps: int = 2,
    max_depth: int = 32,
    codon_values: int = 256,
    observer: Callable[[MappingSample], None] | None = None,
) -> tuple[tuple[MappingSample, ...], SamplingSummary]:
    """Sample fixed-length genomes with an RNG local to characterization."""
    if (
        type(samples) is not int
        or type(genome_length) is not int
        or type(seed) is not int
        or samples < 1
        or genome_length < 1
        or seed < 0
        or type(max_wraps) is not int
        or type(max_depth) is not int
        or type(codon_values) is not int
        or max_wraps < 0
        or max_depth < 0
        or codon_values < 1
    ):
        raise ValueError(
            "sampling counts must be positive and mapping limits must be non-negative"
        )
    rng = np.random.default_rng(seed)
    observations = tuple(
        _observe(
            _map_one(grammar, rng, genome_length, max_wraps, max_depth, codon_values),
            observer,
        )
        for _ in range(samples)
    )
    return observations, _summarize(observations)


def _map_one(
    grammar: Grammar,
    rng: np.random.Generator,
    length: int,
    max_wraps: int,
    max_depth: int,
    codon_values: int,
) -> MappingSample:
    genome = tuple(int(value) for value in rng.integers(0, codon_values, length))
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
        len(observations),
        len(valid),
        len(observations) - len(valid),
        len({sample.genome for sample in observations}),
        len({sample.result.phenotype for sample in valid}),
        failures,
    )


def _observe(
    sample: MappingSample, observer: Callable[[MappingSample], None] | None
) -> MappingSample:
    if observer is not None:
        observer(sample)
    return sample
