"""Explicit GE survival-policy contracts."""

import pytest

from mohh.grammar import map_genome, parse_bnf
from mohh.search.ge.configuration import GESearchConfig
from mohh.search.ge.core import Individual, replace


def _individual(grammar, candidate_id: str, codon: int, fitness: float) -> Individual:
    genome = (codon,)
    return Individual(
        genome,
        map_genome(grammar, genome),
        fitness=fitness,
        candidate_id=candidate_id,
    )


def test_lambda_only_selects_from_offspring_and_supports_lambda_greater_than_mu():
    grammar = parse_bnf("<start> ::= cx | pmx | ox")
    parents = tuple(
        _individual(grammar, f"parent-{index}", index, 0.0)
        for index in range(2)
    )
    children = tuple(
        _individual(grammar, f"child-{index}", index + 2, float(index))
        for index in range(3)
    )

    survivors = replace(
        parents,
        children,
        survival_strategy="lambda_only",
    )

    assert len(survivors) == 2
    assert {item.candidate_id for item in survivors} == {"child-0", "child-1"}


def test_lambda_only_requires_enough_offspring():
    with pytest.raises(ValueError, match="offspring_size"):
        GESearchConfig(
            population_size=4,
            offspring_size=2,
            survival_strategy="lambda_only",
        )
