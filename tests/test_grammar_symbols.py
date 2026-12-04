"""Per-symbol grammar characterization tests."""

from mohh.characterization import analyze_symbols
from mohh.grammar import parse_bnf


def test_symbol_metrics_report_references_and_minimum_derivation():
    grammar = parse_bnf(
        "<start> ::= <expr>\n<expr> ::= <expr> | cx\n<dead> ::= <missing>"
    )
    metrics = analyze_symbols(grammar)
    assert metrics["start"].incoming_references == 0
    assert metrics["start"].outgoing_references == 1
    assert metrics["start"].minimum_derivation_depth == 2
    assert metrics["expr"].terminal_alternatives == 1
    assert metrics["expr"].recursive_alternatives == 1
    assert metrics["dead"].minimum_derivation_depth is None
