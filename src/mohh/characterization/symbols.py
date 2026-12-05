"""Per-symbol structural metrics for validated BNF grammars."""

from dataclasses import dataclass
from math import inf

from mohh.characterization.probabilities import modulo_probabilities
from mohh.characterization.symbol_recursion import recursive_alternatives
from mohh.grammar.parser import Grammar


@dataclass(frozen=True)
class SymbolMetrics:
    """Per-symbol counts; reference counts count token occurrences."""

    alternatives: int
    incoming_references: int
    outgoing_references: int
    terminal_alternatives: int
    recursive_alternatives: int
    minimum_derivation_depth: int | None
    minimum_codon_consumption: int | None
    expected_pending_delta: float
    directly_recursive_alternatives: int = 0
    indirectly_recursive_alternatives: int = 0


def analyze_symbols(
    grammar: Grammar, *, codon_values: int = 256
) -> dict[str, SymbolMetrics]:
    """Calculate local metrics without modifying the grammar model."""
    if isinstance(codon_values, bool) or not isinstance(codon_values, int):
        raise ValueError("codon_values must be an integer")
    if codon_values < 1:
        raise ValueError("codon_values must be positive")
    incoming = {symbol: 0 for symbol in grammar.productions}
    depths = {symbol: inf for symbol in grammar.productions}
    codons = {symbol: inf for symbol in grammar.productions}
    direct_recursive, indirect_recursive = recursive_alternatives(grammar)
    for choices in grammar.productions.values():
        for choice in choices:
            for token in choice:
                if _is_nonterminal(token) and token[1:-1] in incoming:
                    incoming[token[1:-1]] += 1
    changed = True
    while changed:
        changed = False
        for symbol, choices in grammar.productions.items():
            depth = min(
                (_choice_depth(choice, depths) for choice in choices), default=inf
            )
            consumption = min(
                (_choice_consumption(choice, codons) for choice in choices),
                default=inf,
            )
            if depth < depths[symbol] or consumption < codons[symbol]:
                depths[symbol] = min(depths[symbol], depth)
                codons[symbol] = min(codons[symbol], consumption)
                changed = True
    return {
        symbol: _metrics(
            symbol,
            choices,
            incoming[symbol],
            depths,
            codons,
            codon_values,
            direct_recursive[symbol],
            indirect_recursive[symbol],
        )
        for symbol, choices in grammar.productions.items()
    }


def _metrics(
    symbol: str,
    choices: tuple[tuple[str, ...], ...],
    incoming: int,
    depths: dict[str, float],
    codons: dict[str, float],
    codon_values: int,
    direct_recursive: int,
    indirect_recursive: int,
) -> SymbolMetrics:
    return SymbolMetrics(
        alternatives=len(choices),
        incoming_references=incoming,
        outgoing_references=sum(
            _is_nonterminal(token) for choice in choices for token in choice
        ),
        terminal_alternatives=sum(
            not any(_is_nonterminal(token) for token in choice) for choice in choices
        ),
        recursive_alternatives=direct_recursive + indirect_recursive,
        minimum_derivation_depth=_finite_value(depths[symbol]),
        minimum_codon_consumption=_finite_value(codons[symbol]),
        expected_pending_delta=_expected_pending_delta(choices, codon_values),
        directly_recursive_alternatives=direct_recursive,
        indirectly_recursive_alternatives=indirect_recursive,
    )


def _expected_pending_delta(
    choices: tuple[tuple[str, ...], ...], codon_values: int
) -> float:
    if not choices:
        return 0.0
    probabilities = modulo_probabilities(
        len(choices), codon_values=codon_values
    ).probabilities
    return sum(
        probability * (sum(_is_nonterminal(token) for token in choice) - 1)
        for probability, choice in zip(probabilities, choices, strict=True)
    )


def _choice_depth(choice: tuple[str, ...], depths: dict[str, float]) -> float:
    children = [
        depths.get(token[1:-1], inf) for token in choice if _is_nonterminal(token)
    ]
    return (
        1 + max(children, default=0) if all(value < inf for value in children) else inf
    )


def _choice_consumption(choice: tuple[str, ...], codons: dict[str, float]) -> float:
    children = [
        codons.get(token[1:-1], inf) for token in choice if _is_nonterminal(token)
    ]
    return 1 + sum(children) if all(value < inf for value in children) else inf


def _finite_value(value: float) -> int | None:
    return int(value) if value < inf else None


def _is_nonterminal(token: str) -> bool:
    return token.startswith("<") and token.endswith(">")
