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
from collections.abc import Sequence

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
        return _build(genome, None, 0, 1, 0, 0, True, "EMPTY_GENOME")
    n_input = len(genome)
    used, nodes, wraps, seen_depth = 0, 1, -1, 1
    output: list[str] = []
    pending: deque[tuple[str, int]] = deque([(f"<{grammar.start}>", 1)])
    depth_exhausted = False
    while wraps < max_wraps and pending:
        if _depth_exceeded(max_depth, seen_depth):
            depth_exhausted = True
            break
        if _should_wrap(used, n_input, pending):
            wraps += 1
        token, current_depth = pending.popleft()
        seen_depth = max(seen_depth, current_depth)
        if not _is_nonterminal(token):
            output.append(token)
            continue
        choices = grammar.productions.get(token[1:-1])
        if choices is None:
            return _build(
                genome,
                None,
                used,
                nodes,
                wraps + 1,
                seen_depth,
                True,
                "UNDEFINED_SYMBOL",
            )
        if not choices:
            return _build(
                genome,
                None,
                used,
                nodes,
                wraps + 1,
                seen_depth,
                True,
                "NONPRODUCTIVE_RULE",
            )
        nt_count = _expand(choices, genome, used, pending, current_depth)
        used += 1
        nodes += nt_count if nt_count else 1
    if pending:
        reason = "DEPTH_LIMIT" if depth_exhausted else "WRAP_LIMIT"
        return _build(genome, None, used, nodes, wraps + 1, seen_depth, True, reason)
    return _build(
        genome, tuple(output), used, nodes, wraps + 1, seen_depth, False, None
    )


def _expand(
    choices: Sequence[tuple[str, ...]],
    genome: tuple[int, ...],
    used: int,
    pending: deque[tuple[str, int]],
    current_depth: int,
) -> int:
    production = choices[genome[used % len(genome)] % len(choices)]
    nt_count = 0
    for child in reversed(production):
        pending.appendleft((child, current_depth + 1))
        if _is_nonterminal(child):
            nt_count += 1
    return nt_count


def _depth_exceeded(max_depth: int, seen_depth: int) -> bool:
    return bool(max_depth) and seen_depth > max_depth


def _should_wrap(used: int, n_input: int, pending: deque[tuple[str, int]]) -> bool:
    return (
        used % n_input == 0
        and used > 0
        and any(_is_nonterminal(token) for token, _ in pending)
    )


def _is_nonterminal(token: str) -> bool:
    return token.startswith("<") and token.endswith(">")


def _build(
    genome: tuple[int, ...],
    phenotype: tuple[str, ...] | None,
    used: int,
    nodes: int,
    wraps: int,
    depth: int,
    invalid: bool,
    reason: str | None,
) -> MappingResult:
    n_input = len(genome)
    cursor = used % n_input if n_input else 0
    positions = tuple(sorted({index % n_input for index in range(used)}))
    return MappingResult(
        phenotype=phenotype,
        genome=genome,
        used_codons=used,
        codon_cursor=cursor,
        unique_codon_positions_used=positions,
        expansions=used,
        nodes=nodes,
        wraps=wraps,
        depth=depth,
        invalid=invalid,
        failure_reason=reason,
    )
