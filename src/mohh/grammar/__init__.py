"""BNF grammar model and deterministic genome mapping."""

from mohh.grammar.identity import GrammarIdentity, fingerprint_grammar, identify_grammar
from mohh.grammar.interpreter import interpret_permutation
from mohh.grammar.mapper import MappingResult, map_genome
from mohh.grammar.mapping_morales import map_genome_morales
from mohh.grammar.observability import MappingEvent, MappingObserver
from mohh.grammar.parser import Grammar, parse_bnf

__all__ = [
    "Grammar",
    "GrammarIdentity",
    "MappingResult",
    "MappingEvent",
    "MappingObserver",
    "interpret_permutation",
    "identify_grammar",
    "fingerprint_grammar",
    "map_genome",
    "map_genome_morales",
    "parse_bnf",
]
