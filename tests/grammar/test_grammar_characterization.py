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


def test_recursion_metrics_distinguish_direct_and_mutual_recursion():
    grammar = parse_bnf("<start> ::= <a>\n<a> ::= <b> | x\n<b> ::= <a> | y\n")
    metrics = analyze_grammar(grammar)
    assert metrics.directly_recursive_production_count == 0
    assert metrics.indirectly_recursive_production_count == 2
    assert metrics.indirectly_recursive_symbol_count == 2
    assert metrics.recursive_production_count == 2
    assert metrics.recursive_component_count == 1
    assert metrics.cycle_symbol_count == 2
    assert metrics.dependency_cycle_count == 1
    assert metrics.productive_recursive_component_count == 1


def test_multiple_direct_recursive_alternatives_are_counted_individually():
    grammar = parse_bnf("<start> ::= <expr>\n<expr> ::= <expr> | <expr><expr> | x")
    metrics = analyze_grammar(grammar)
    assert metrics.directly_recursive_production_count == 2
    assert metrics.directly_recursive_symbol_count == 1


def test_recursive_component_with_mixed_productivity_is_not_misclassified():
    grammar = parse_bnf("<start> ::= <a>\n<a> ::= <b> | x\n<b> ::= <a> <missing>\n")
    metrics = analyze_grammar(grammar)
    assert metrics.recursive_component_count == 1
    assert metrics.productive_recursive_component_count == 0
    assert metrics.nonproductive_recursive_component_count == 0
    assert metrics.partially_productive_recursive_component_count == 1


def test_symbol_metrics_report_expected_pending_growth():
    from mohh.characterization.symbols import analyze_symbols

    grammar = parse_bnf("<start> ::= <a><a> | x")
    metrics = analyze_symbols(grammar)["start"]
    assert metrics.expected_pending_delta == 0.0


def test_cycle_components_handles_deep_graphs_without_python_recursion():
    from mohh.characterization.grammar_graph import cycle_components

    symbols = {f"n{index}" for index in range(1500)}
    references = {f"n{index}": {f"n{index + 1}"} for index in range(1499)}
    references["n1499"] = {"n1498"}

    components = cycle_components(references, symbols)

    assert components == [{"n1498", "n1499"}]
