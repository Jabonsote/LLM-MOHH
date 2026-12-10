"""Pure grammar and mapper tests; no scientific equivalence claim."""

from dataclasses import replace

import pytest

from mohh.grammar import Grammar, MappingResult, map_genome, parse_bnf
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


def test_mapper_reports_tree_depth_and_accumulated_wrapping():
    linear = parse_bnf("<start> ::= <a>\n<a> ::= <b>\n<b> ::= <c>\n<c> ::= cx")
    result = map_genome(linear, (0, 0, 0, 0), max_wraps=0)
    assert result.depth == 4
    assert result.used_codons == 4
    assert result.codon_cursor == 4


def test_mapper_preserves_leftmost_derivation_order_with_queue_optimization():
    grammar = parse_bnf("<start> ::= <left> <right>\n<left> ::= l\n<right> ::= r")
    result = map_genome(grammar, (0, 0, 0))
    assert result.phenotype == ("l", "r")


def test_mapper_reports_accumulated_consumption_and_positions_after_wrap():
    grammar = parse_bnf("<start> ::= <a>\n<a> ::= <a> | cx")
    result = map_genome(grammar, (0,), max_wraps=3, max_depth=10)
    assert result.invalid
    assert result.failure_reason == "WRAP_LIMIT"
    assert result.used_codons == 4
    assert result.unique_codon_positions_used == (0,)


def test_validation_rejects_undefined_symbols():
    grammar = parse_bnf("<start> ::= <missing>")
    with pytest.raises(ValueError, match="undefined"):
        validate_grammar(grammar)


def test_mapper_exposes_unused_positions():
    grammar = parse_bnf("<start> ::= cx")
    result = map_genome(grammar, (0, 1, 2))
    assert result.unique_codon_positions_used == (0,)
    assert result.unused_codon_positions == (1, 2)


def test_mapper_rejects_negative_limits():
    grammar = parse_bnf("<start> ::= cx")
    with pytest.raises(ValueError, match="limits"):
        map_genome(grammar, (0,), max_depth=-1)
    with pytest.raises(ValueError, match="limits"):
        map_genome(grammar, (0,), max_wraps=-1)


def test_mapper_rejects_non_integer_limits():
    grammar = parse_bnf("<start> ::= cx")
    with pytest.raises(ValueError, match="integers"):
        map_genome(grammar, (0,), max_depth=1.0)
    with pytest.raises(ValueError, match="integers"):
        map_genome(grammar, (0,), max_wraps=True)


def test_mapper_fails_empty_genome_and_emits_failure_event():
    grammar = parse_bnf("<start> ::= cx")
    events = []

    result = map_genome(grammar, (), observer=events.append)

    assert result.failure_reason == "EMPTY_GENOME"
    assert result.invalid
    assert [event.kind for event in events] == ["mapping_started", "mapping_failed"]
    assert events[-1].reason == "EMPTY_GENOME"


def test_mapper_emits_failure_event_when_wrap_limit_is_exceeded():
    grammar = parse_bnf("<start> ::= <start>")
    events = []

    result = map_genome(grammar, (0,), max_wraps=0, observer=events.append)

    assert result.failure_reason == "WRAP_LIMIT"
    assert events[-1].kind == "mapping_failed"
    assert events[-1].reason == "WRAP_LIMIT"


def test_mapper_observer_is_passive_and_structured():
    grammar = parse_bnf("<start> ::= <op>\n<op> ::= cx | pmx")
    events = []
    plain = map_genome(grammar, (1, 0))
    observed = map_genome(grammar, (1, 0), observer=events.append)
    assert observed == plain
    assert [event.kind for event in events] == [
        "mapping_started",
        "production_selected",
        "production_selected",
        "mapping_completed",
    ]


def test_parser_splits_adjacent_nonterminals():
    grammar = parse_bnf("<start> ::= <left><right>\n<left> ::= x\n<right> ::= y")
    assert grammar.productions["start"] == (("<left>", "<right>"),)


@pytest.mark.parametrize(
    "text",
    (
        "not a production",
        "start ::= cx",
        "<start> cx",
        "<start> ::= ",
        "<start> ::= <bad token>",
    ),
)
def test_parser_rejects_malformed_bnf(text):
    with pytest.raises(ValueError):
        parse_bnf(text)


def test_mapper_reports_undefined_and_nonproductive_rules():
    undefined = Grammar({"start": (("<missing>",),)}, "start")
    assert map_genome(undefined, (0,)).failure_reason == "UNDEFINED_SYMBOL"
    empty_rule = Grammar({"start": ()}, "start")
    assert map_genome(empty_rule, (0,)).failure_reason == "NONPRODUCTIVE_RULE"


def test_mapper_reports_exact_depth_limit():
    grammar = parse_bnf("<start> ::= <next>\n<next> ::= cx")
    result = map_genome(grammar, (0, 0), max_depth=1)
    assert result.invalid
    assert result.failure_reason == "DEPTH_LIMIT"


def test_mapping_result_rejects_inconsistent_counters_and_status():
    values = ("cx",), (0,), 1, 1, (0,), 1, 2, 0, 1, False, None
    with pytest.raises(ValueError, match="cursor"):
        MappingResult(values[0], values[1], 1, 2, values[4], 1, 2, 0, 1, False)
    with pytest.raises(ValueError, match="failure reason"):
        MappingResult(*values[:-2], True, None)
    with pytest.raises(ValueError, match="codon counters"):
        MappingResult(values[0], values[1], 0, 1, values[4], 1, 2, 0, 1, False)
    with pytest.raises(ValueError, match="phenotype"):
        MappingResult(None, values[1], 1, 1, values[4], 1, 2, 0, 1, False)


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("used_codons", -1, "non-negative integers"),
        ("depth", True, "non-negative integers"),
        ("unique_codon_positions_used", (0, 0), "positions are invalid"),
        ("invalid", 1, "flag must be boolean"),
    ],
)
def test_mapping_result_rejects_invalid_contract_fields(field, value, message):
    result = MappingResult(("cx",), (0,), 1, 1, (0,), 1, 2, 0, 1, False)
    with pytest.raises(ValueError, match=message):
        replace(result, **{field: value})


def test_interpreter_rejects_incompatible_primitive_capabilities():
    from mohh.grammar.interpreter import interpret_permutation
    from mohh.operators.primitives import Primitive, PrimitiveRegistry

    registry = PrimitiveRegistry(
        {
            "pair": Primitive(
                "pair", "permutation", 2, lambda first, second, rng: (first, second)
            ),
            "unary": Primitive(
                "unary", "permutation", 1, lambda first, second, rng: (first, second)
            ),
        }
    )
    with pytest.raises(ValueError, match="arity"):
        interpret_permutation(("pair", "unary"), registry)


def test_interpreter_rejects_incompatible_primitive_representations():
    from mohh.grammar.interpreter import interpret_permutation
    from mohh.operators.primitives import Primitive, PrimitiveRegistry

    registry = PrimitiveRegistry(
        {
            "permutation": Primitive(
                "permutation", "permutation", 2, lambda a, b, r: (a, b)
            ),
            "real": Primitive("real", "real", 2, lambda a, b, r: (a, b)),
        }
    )
    with pytest.raises(ValueError, match="representation"):
        interpret_permutation(("permutation", "real"), registry)


def test_interpreter_returns_single_trusted_primitive():
    from mohh.grammar.interpreter import interpret_permutation

    operator = interpret_permutation(("cx",))
    assert operator.name == "cx"


@pytest.mark.parametrize("phenotype", (None, ()))
def test_interpreter_rejects_empty_phenotypes(phenotype):
    from mohh.grammar.interpreter import interpret_permutation

    with pytest.raises(ValueError, match="primitives"):
        interpret_permutation(phenotype)
