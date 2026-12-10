"""Tests for Morales' hierarchical permutation grammar."""

from pathlib import Path

import numpy as np
import pytest

from mohh.grammar import interpret_permutation, map_genome, parse_bnf
from mohh.operators.morales_grammar import (
    fill_first_occurring,
    map_list,
    morales_expression_operator,
)

GRAMMAR = Path(__file__).resolve().parents[1] / "configs/grammars/morales-naturals.bnf"


def test_morales_grammar_maps_to_valid_permutation_operators():
    grammar = parse_bnf(GRAMMAR.read_text(encoding="utf-8"))
    rng = np.random.default_rng(0)
    first = np.arange(8)
    second = np.random.default_rng(1).permutation(8)
    valid = 0
    for _ in range(50):
        genome = tuple(int(value) for value in rng.integers(0, 256, 24))
        mapping = map_genome(grammar, genome, max_wraps=4, max_depth=16)
        if mapping.invalid:
            continue
        operator = interpret_permutation(mapping.phenotype)
        child_a, child_b = operator.implementation(
            first, second, np.random.default_rng(2)
        )
        assert sorted(child_a.tolist()) == list(range(8))
        assert sorted(child_b.tolist()) == list(range(8))
        valid += 1
    assert valid > 0


def test_morales_expression_interpreter_rejects_unknown_symbols():
    with pytest.raises(ValueError, match="invalid Morales expression"):
        morales_expression_operator("os.system(x)")
    with pytest.raises(ValueError, match="unknown Morales symbol"):
        morales_expression_operator("shell(x)")


def test_morales_expression_rejects_unbalanced_calls():
    with pytest.raises(ValueError, match="unclosed"):
        morales_expression_operator("reverse(x")


def test_map_list_indexes_both_parents():
    x = np.array([0, 1, 2])
    y = np.array([2, 0, 1])

    new_x, new_y = map_list(x, y)

    assert new_x.tolist() == [2, 0, 1]
    assert new_y.tolist() == [2, 0, 1]


def test_fill_first_occurring_completes_masked_values():
    preserved = np.array([0, -1, 2, -1])
    filler = np.array([2, 3, 0, 1])

    assert fill_first_occurring(preserved, filler).tolist() == [0, 3, 2, 1]
