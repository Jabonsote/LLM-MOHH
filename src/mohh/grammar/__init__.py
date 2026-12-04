"""BNF grammar model and deterministic genome mapping."""

from mohh.grammar.interpreter import interpret_permutation
from mohh.grammar.mapper import MappingResult, map_genome
from mohh.grammar.observability import MappingEvent, MappingObserver
from mohh.grammar.parser import Grammar, parse_bnf

__all__ = [
    "Grammar",
    "MappingResult",
    "MappingEvent",
    "MappingObserver",
    "interpret_permutation",
    "map_genome",
    "parse_bnf",
]
