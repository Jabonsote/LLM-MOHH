"""Per-symbol grammar characterization tests."""

from mohh.characterization import analyze_symbols
from mohh.grammar import Grammar, parse_bnf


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


def test_depth_and_codon_consumption_use_different_tree_measures():
    grammar = parse_bnf("<start> ::= <left> <right>\n<left> ::= x\n<right> ::= y")
    metrics = analyze_symbols(grammar)
    assert metrics["start"].minimum_derivation_depth == 2
    assert metrics["start"].minimum_codon_consumption == 3


def test_empty_production_set_is_characterized_as_nonproductive():
    grammar = Grammar({"start": ()}, "start")
    metrics = analyze_symbols(grammar)["start"]
    assert metrics.alternatives == 0
    assert metrics.expected_pending_delta == 0.0
    assert metrics.minimum_derivation_depth is None


def test_symbol_probabilities_use_the_configured_codon_domain():
    grammar = parse_bnf("<start> ::= x | <start> | <start>")
    metrics = analyze_symbols(grammar, codon_values=4)["start"]
    assert metrics.expected_pending_delta == -0.5


def test_recursive_alternatives_match_complete_tokens():
    grammar = parse_bnf("<start> ::= <start> | <start2>\n<start2> ::= x")
    assert analyze_symbols(grammar)["start"].recursive_alternatives == 1


def test_symbol_metrics_distinguish_mutual_recursion():
    grammar = parse_bnf("<start> ::= <a>\n<a> ::= <b> | x\n<b> ::= <a> | y")
    metrics = analyze_symbols(grammar)
    assert metrics["a"].directly_recursive_alternatives == 0
    assert metrics["a"].indirectly_recursive_alternatives == 1
    assert metrics["b"].directly_recursive_alternatives == 0
    assert metrics["b"].indirectly_recursive_alternatives == 1
    assert metrics["a"].recursive_alternatives == 1
