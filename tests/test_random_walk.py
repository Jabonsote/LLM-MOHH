"""Deterministic neutral random-walk characterization tests."""

import pytest

from mohh.characterization.random_walk import random_walk
from mohh.grammar import parse_bnf


def test_random_walk_records_initial_state_and_one_codon_changes():
    steps = random_walk(
        parse_bnf("<start> ::= cx | pmx"),
        (1, 2, 3),
        steps=3,
        seed=5,
    )
    assert len(steps) == 4
    assert steps[0].genome == (1, 2, 3)
    assert steps[0].hamming_from_initial == 0
    assert all(item.hamming_from_previous == 1 for item in steps[1:])
    assert steps == random_walk(
        parse_bnf("<start> ::= cx | pmx"), (1, 2, 3), steps=3, seed=5
    )


def test_random_walk_rejects_empty_genomes_and_zero_steps():
    grammar = parse_bnf("<start> ::= cx")
    with pytest.raises(ValueError, match="positive"):
        random_walk(grammar, (), steps=1, seed=1)
    with pytest.raises(ValueError, match="positive"):
        random_walk(grammar, (1,), steps=0, seed=1)
    with pytest.raises(ValueError, match="positive"):
        random_walk(grammar, (1,), steps=True, seed=1)


@pytest.mark.parametrize("kwargs", [{"seed": -1}, {"seed": True}, {"max_depth": -1}])
def test_random_walk_rejects_invalid_profile(kwargs):
    grammar = parse_bnf("<start> ::= cx")
    with pytest.raises(ValueError, match="profile"):
        random_walk(grammar, (1,), steps=1, **{"seed": 1, **kwargs})
