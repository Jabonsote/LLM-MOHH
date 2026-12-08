"""Differential checks of the BNF mapper against the pinned Morales source.

Where the original ``map_ind_from_genome`` maps a genome successfully, the
bounded mapper must agree exactly on phenotype and consumed codons. Wrap/depth
exhaustion accounting is known to differ: the original aborts the whole loop,
while the bounded mapper fails the offending node. That gap is characterized in
``GOAL.md`` and not claimed equivalent here.
"""

import os
from pathlib import Path

import pytest

from mohh.grammar import parse_bnf
from mohh.grammar.mapper import map_genome
from mohh.grammar.mapping_morales import map_genome_morales
from tests.reference.morales_source import load_morales_mapper

REFERENCE_ROOT = os.getenv("MORALES_REFERENCE_ROOT")
REFERENCE_AVAILABLE = REFERENCE_ROOT is not None and Path(REFERENCE_ROOT).is_dir()
GRAMMAR = "<start> ::= <a> <b>\n<a> ::= x | <a> y\n<b> ::= z | <b> w\n"
GENOMES = (
    (0, 1, 2, 3),
    (1, 0, 1, 0),
    (5, 5, 5, 5),
    (0, 0, 0, 0),
    (3, 2, 1, 0, 4, 2),
    (0,),
)


def _grammar_shim(grammar):
    rules = {}
    for symbol, productions in grammar.productions.items():
        choices = []
        for production in productions:
            choices.append(
                {
                    "choice": [
                        {
                            "symbol": token,
                            "type": (
                                "NT"
                                if token.startswith("<") and token.endswith(">")
                                else "T"
                            ),
                        }
                        for token in production
                    ]
                }
            )
        rules[f"<{symbol}>"] = {"choices": choices, "no_choices": len(productions)}
    return type(
        "_ShimGrammar",
        (),
        {
            "start_rule": {"symbol": f"<{grammar.start}>", "type": "NT"},
            "rules": rules,
        },
    )()


def _morales_mapping(reference, grammar, genome, max_depth, max_wraps):
    shim = _grammar_shim(grammar)
    reference.__globals__["Params"] = lambda: {
        "MAX_TREE_DEPTH": max_depth,
        "MAX_WRAPS": max_wraps,
        "BNF_GRAMMAR": shim,
    }
    phenotype, _genome, _tree, _nodes, invalid, _depth, used = reference(list(genome))
    return phenotype, bool(invalid), used


@pytest.mark.skipif(
    not REFERENCE_AVAILABLE, reason="pinned Morales checkout unavailable"
)
@pytest.mark.parametrize("max_wraps", [0, 1, 2])
@pytest.mark.parametrize("max_depth", [10, 90])
@pytest.mark.parametrize("genome", GENOMES)
def test_successful_morales_mappings_match_bounded_mapper(genome, max_depth, max_wraps):
    grammar = parse_bnf(GRAMMAR)
    reference = load_morales_mapper(Path(REFERENCE_ROOT))
    phenotype, invalid, used = _morales_mapping(
        reference, grammar, genome, max_depth, max_wraps
    )
    if invalid:
        pytest.skip("original rejects this genome; divergence characterized in GOAL.md")

    result = map_genome(
        grammar, tuple(genome), max_wraps=max_wraps, max_depth=max_depth
    )

    assert not result.invalid
    assert "".join(result.phenotype) == phenotype
    assert result.used_codons == used


@pytest.mark.skipif(
    not REFERENCE_AVAILABLE, reason="pinned Morales checkout unavailable"
)
def test_equivalence_domain_is_exercised():
    grammar = parse_bnf(GRAMMAR)
    reference = load_morales_mapper(Path(REFERENCE_ROOT))
    valid = [
        genome
        for genome in GENOMES
        if not _morales_mapping(reference, grammar, genome, 90, 2)[1]
    ]
    assert valid, "no genome maps successfully; the equivalence check would be empty"


@pytest.mark.skipif(
    not REFERENCE_AVAILABLE, reason="pinned Morales checkout unavailable"
)
@pytest.mark.parametrize("max_wraps", [0, 1, 2])
@pytest.mark.parametrize("max_depth", [0, 10, 90])
@pytest.mark.parametrize("genome", GENOMES)
def test_morales_profile_matches_original_exactly(genome, max_depth, max_wraps):
    grammar = parse_bnf(GRAMMAR)
    reference = load_morales_mapper(Path(REFERENCE_ROOT))
    phenotype, invalid, used = _morales_mapping(
        reference, grammar, genome, max_depth, max_wraps
    )

    result = map_genome_morales(
        grammar, tuple(genome), max_wraps=max_wraps, max_depth=max_depth
    )

    assert result.invalid == invalid
    assert result.used_codons == used
    if invalid:
        assert result.phenotype is None
    else:
        assert "".join(result.phenotype) == phenotype
