"""Bounded, deterministic expansion of BNF genomes."""

from dataclasses import dataclass

from mohh.grammar.parser import Grammar


@dataclass(frozen=True)
class MappingResult:
    phenotype: tuple[str, ...] | None
    genome: tuple[int, ...]
    used_codons: int
    wraps: int
    depth: int
    invalid: bool


def map_genome(
    grammar: Grammar,
    genome: tuple[int, ...],
    *,
    max_wraps: int = 2,
    max_depth: int = 32,
) -> MappingResult:
    """Expand a genome without evaluating generated code."""
    if not genome:
        return MappingResult(None, genome, 0, 0, 0, True)
    pending = [f"<{grammar.start}>"]
    output: list[str] = []
    cursor = wraps = depth = 0
    while pending:
        token = pending.pop(0)
        if not (token.startswith("<") and token.endswith(">")):
            output.append(token)
            continue
        choices = grammar.productions.get(token[1:-1])
        if choices is None or depth >= max_depth:
            return MappingResult(None, genome, cursor, wraps, depth, True)
        if cursor >= len(genome):
            wraps += 1
            cursor = 0
            if wraps > max_wraps:
                return MappingResult(None, genome, cursor, wraps, depth, True)
        choice = choices[genome[cursor] % len(choices)]
        cursor += 1
        pending[0:0] = list(choice)
        depth = max(depth, len(output) + len(pending))
    return MappingResult(tuple(output), genome, cursor, wraps, depth, False)
