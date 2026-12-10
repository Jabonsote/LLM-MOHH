"""Decoding rules for the pinned Morales mapping profile."""

from collections import deque
from collections.abc import Sequence


def is_nonterminal(token: str) -> bool:
    """Return whether a grammar token still requires expansion."""
    return token.startswith("<") and token.endswith(">")


def depth_exceeded(max_depth: int, seen_depth: int) -> bool:
    """Return whether Morales' falsy unlimited depth check is violated."""
    return bool(max_depth) and seen_depth > max_depth


def should_wrap(used: int, n_input: int, pending: deque[tuple[str, int]]) -> bool:
    """Return whether Morales wraps after consuming a full genome prefix."""
    return (
        used % n_input == 0
        and used > 0
        and any(is_nonterminal(token) for token, _ in pending)
    )


def expand_production(
    choices: Sequence[tuple[str, ...]],
    genome: tuple[int, ...],
    used: int,
    pending: deque[tuple[str, int]],
    current_depth: int,
) -> int:
    """Expand one production and count pending nonterminals it adds."""
    production = choices[genome[used % len(genome)] % len(choices)]
    nt_count = 0
    for child in reversed(production):
        pending.appendleft((child, current_depth + 1))
        if is_nonterminal(child):
            nt_count += 1
    return nt_count
