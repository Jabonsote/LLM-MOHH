"""Opt-in genome mapping that reproduces the pinned Morales loop exactly.

The bounded mapper in :mod:`mohh.grammar.mapper` fails the offending node and
keeps richer counters. This profile instead ports ``map_ind_from_genome`` from
Morales' ``core/representation/mapper.py`` (commit
``e68afe1fef6ea18b8fe6ad8d16d9a3bcb0e49bf1``) with the same control flow: the
depth check aborts the whole loop, wrapping is decided from the pending
nonterminal count, and codons are read with ``used_input % n_input``. It is
opt-in so the default mapping semantics stay unchanged, and it emits no
observability events.
"""

from collections import deque

from mohh.grammar._mapping_morales_result import build_result
from mohh.grammar._mapping_morales_rules import (
    depth_exceeded,
    expand_production,
    is_nonterminal,
    should_wrap,
)
from mohh.grammar.mapping_engine import validate_limits
from mohh.grammar.mapping_support import MappingResult
from mohh.grammar.parser import Grammar

__all__ = ["map_genome_morales"]


def map_genome_morales(
    grammar: Grammar,
    genome: tuple[int, ...],
    *,
    max_wraps: int,
    max_depth: int,
) -> MappingResult:
    """Map a genome with Morales' original wrap/depth accounting.

    ``max_depth == 0`` means unlimited, matching the original falsy check.
    """
    validate_limits(max_wraps, max_depth)
    if not genome:
        return build_result(genome, None, 0, 1, 0, 0, True, "EMPTY_GENOME")
    n_input = len(genome)
    used, nodes, wraps, seen_depth = 0, 1, -1, 1
    output: list[str] = []
    pending: deque[tuple[str, int]] = deque([(f"<{grammar.start}>", 1)])
    depth_exhausted = False
    while wraps < max_wraps and pending:
        if depth_exceeded(max_depth, seen_depth):
            depth_exhausted = True
            break
        if should_wrap(used, n_input, pending):
            wraps += 1
        token, current_depth = pending.popleft()
        seen_depth = max(seen_depth, current_depth)
        if not is_nonterminal(token):
            output.append(token)
            continue
        failure = _production_failure(
            grammar, token, genome, used, nodes, wraps, seen_depth
        )
        if failure is not None:
            return failure
        nt_count = expand_production(
            grammar.productions[token[1:-1]], genome, used, pending, current_depth
        )
        used += 1
        nodes += nt_count if nt_count else 1
    if pending:
        reason = "DEPTH_LIMIT" if depth_exhausted else "WRAP_LIMIT"
        return build_result(
            genome, None, used, nodes, wraps + 1, seen_depth, True, reason
        )
    return build_result(
        genome, tuple(output), used, nodes, wraps + 1, seen_depth, False, None
    )


def _production_failure(
    grammar: Grammar,
    token: str,
    genome: tuple[int, ...],
    used: int,
    nodes: int,
    wraps: int,
    seen_depth: int,
) -> MappingResult | None:
    name = token[1:-1]
    if name not in grammar.productions:
        return build_result(
            genome,
            None,
            used,
            nodes,
            wraps + 1,
            seen_depth,
            True,
            "UNDEFINED_SYMBOL",
        )
    if not grammar.productions[name]:
        return build_result(
            genome,
            None,
            used,
            nodes,
            wraps + 1,
            seen_depth,
            True,
            "NONPRODUCTIVE_RULE",
        )
    return None
