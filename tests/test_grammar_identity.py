"""Stable identity tests for grammar resources."""

import pytest

from mohh.grammar import Grammar, fingerprint_grammar, identify_grammar, parse_bnf


def test_grammar_identity_is_stable_and_path_independent():
    source = "<start> ::= cx | pmx\n"
    identity = identify_grammar(
        source,
        parse_bnf(source),
        representation="permutation",
        mapper_version="mapper-1",
        primitive_registry_id="primitives-1",
    )
    same = identify_grammar(
        source,
        parse_bnf(source),
        representation="permutation",
        mapper_version="mapper-1",
        primitive_registry_id="primitives-1",
    )
    assert identity == same
    assert len(identity.grammar_id) == 64


def test_grammar_identity_changes_when_effective_configuration_changes():
    source = "<start> ::= cx | pmx\n"
    grammar = parse_bnf(source)
    base = identify_grammar(
        source,
        grammar,
        representation="permutation",
        mapper_version="mapper-1",
        primitive_registry_id="primitives-1",
    )
    changed = identify_grammar(
        source,
        grammar,
        representation="permutation",
        mapper_version="mapper-2",
        primitive_registry_id="primitives-1",
    )
    assert changed.grammar_sha256 == base.grammar_sha256
    assert changed.grammar_id != base.grammar_id


def test_grammar_identity_requires_effective_metadata():
    source = "<start> ::= cx\n"
    with pytest.raises(ValueError, match="metadata"):
        identify_grammar(
            source,
            parse_bnf(source),
            representation="",
            mapper_version="mapper-1",
            primitive_registry_id="primitives-1",
        )


def test_grammar_fingerprint_captures_all_productions_and_alternative_order():
    base = parse_bnf("<start> ::= cx | pmx\n<unused> ::= x")
    same = Grammar({"unused": (("x",),), "start": (("cx",), ("pmx",))}, "start")
    reordered = parse_bnf("<start> ::= pmx | cx\n<unused> ::= x")
    extended = parse_bnf("<start> ::= cx | pmx\n<unused> ::= x | y")

    assert fingerprint_grammar(base) == fingerprint_grammar(same)
    assert fingerprint_grammar(base) != fingerprint_grammar(reordered)
    assert fingerprint_grammar(base) != fingerprint_grammar(extended)


def test_grammar_copies_and_freezes_production_mapping():
    productions = {"start": (("cx",),)}
    grammar = Grammar(productions, "start")
    productions["start"] = (("pmx",),)

    assert grammar.productions["start"] == (("cx",),)
    with pytest.raises(TypeError):
        grammar.productions["start"] = (("ox",),)
