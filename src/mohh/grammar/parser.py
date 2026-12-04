"""Small, ordered BNF parser for trusted grammar resources."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True)
class Grammar:
    productions: Mapping[str, tuple[tuple[str, ...], ...]]
    start: str

    def __post_init__(self) -> None:
        immutable = {
            symbol: tuple(tuple(alternative) for alternative in choices)
            for symbol, choices in self.productions.items()
        }
        object.__setattr__(self, "productions", MappingProxyType(immutable))


def parse_bnf(text: str) -> Grammar:
    """Parse ``<symbol> ::= alternative | alternative`` preserving order."""
    productions: dict[str, tuple[tuple[str, ...], ...]] = {}
    for line_number, raw_line in enumerate(text.splitlines(), 1):
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if "::=" not in line:
            raise ValueError(f"invalid BNF production at line {line_number}")
        left, right = (part.strip() for part in line.split("::=", 1))
        if not left.startswith("<") or not left.endswith(">"):
            raise ValueError(f"invalid nonterminal at line {line_number}")
        symbol = left[1:-1]
        choices = tuple(_tokenize(choice) for choice in right.split("|"))
        if not symbol or not choices or any(not choice for choice in choices):
            raise ValueError(f"empty production at line {line_number}")
        if symbol in productions:
            raise ValueError(f"duplicate production: {symbol}")
        productions[symbol] = choices
    if not productions:
        raise ValueError("grammar must contain at least one production")
    return Grammar(productions, next(iter(productions)))


def _tokenize(choice: str) -> tuple[str, ...]:
    """Split adjacent nonterminals while preserving terminal tokens."""
    tokens = tuple(re.findall(r"<[^>]+>|[^\s<>]+", choice))
    if "".join(tokens) != choice.replace(" ", ""):
        raise ValueError("invalid token in BNF production")
    return tokens
