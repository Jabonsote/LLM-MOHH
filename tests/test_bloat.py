"""Tests for non-invasive population structure metrics."""

import pytest

from mohh.characterization.bloat import measure_population_structure
from mohh.grammar import map_genome, parse_bnf


def test_population_structure_reports_inactive_codons_and_depth():
    grammar = parse_bnf("<start> ::= cx")
    mappings = (
        map_genome(grammar, (1, 2, 3)),
        map_genome(grammar, (4, 5, 6)),
    )
    result = measure_population_structure(mappings)
    assert result.population_size == 2
    assert result.max_genome_length == 3
    assert result.mean_used_codons == 1
    assert result.mean_inactive_ratio == 2 / 3


def test_population_structure_rejects_empty_population():
    with pytest.raises(ValueError, match="empty"):
        measure_population_structure(())


def test_population_structure_rejects_incompatible_observations():
    with pytest.raises(TypeError, match="MappingResult"):
        measure_population_structure((object(),))
