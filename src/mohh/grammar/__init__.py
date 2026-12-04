"""BNF grammar model and deterministic genome mapping."""

from mohh.grammar.mapper import MappingResult, map_genome
from mohh.grammar.parser import Grammar, parse_bnf

__all__ = ["Grammar", "MappingResult", "map_genome", "parse_bnf"]
