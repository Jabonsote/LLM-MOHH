"""Pure grammar and mapper tests; no scientific equivalence claim."""

import pytest

from mohh.grammar import map_genome, parse_bnf
from mohh.grammar.validation import validate_grammar


def test_mapper_preserves_production_order_and_consumes_codons():
    grammar = parse_bnf("<start> ::= <op> <op>\n<op> ::= cx | pmx | ox")
    result = map_genome(grammar, (1, 2, 0))
    assert result.phenotype == ("ox", "cx")
    assert result.used_codons == 3
    assert not result.invalid


def test_mapper_wraps_and_fails_closed_after_limit():
    grammar = parse_bnf("<start> ::= <op>\n<op> ::= <op> | cx")
    result = map_genome(grammar, (0,), max_wraps=1)
    assert result.phenotype is None
    assert result.invalid


def test_validation_rejects_undefined_symbols():
    grammar = parse_bnf("<start> ::= <missing>")
    with pytest.raises(ValueError, match="undefined"):
        validate_grammar(grammar)
