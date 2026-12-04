"""Static grammar characterization tests."""

from mohh.characterization.grammar import analyze_grammar
from mohh.grammar import parse_bnf


def test_static_analysis_reports_structure_and_recursive_cycle():
    grammar = parse_bnf(
        "<start> ::= <expr>\n<expr> ::= <expr> | cx\n<dead> ::= <missing>\n"
    )
    metrics = analyze_grammar(grammar)
    assert metrics.nonterminal_count == 3
    assert metrics.production_count == 4
    assert metrics.terminal_count == 1
    assert metrics.recursive_production_count == 1
    assert metrics.unreachable_symbol_count == 1
    assert metrics.undefined_symbol_count == 1
    assert metrics.nonproductive_symbol_count == 1
    assert metrics.dependency_cycle_count == 1


def test_duplicate_alternatives_are_measured_not_removed():
    grammar = parse_bnf("<start> ::= cx | cx | pmx")
    assert analyze_grammar(grammar).duplicate_production_count == 1
