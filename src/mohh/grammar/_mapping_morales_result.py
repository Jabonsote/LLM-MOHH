"""Result metrics for the pinned Morales mapping profile."""

from mohh.grammar.mapping_support import MappingResult


def build_result(
    genome: tuple[int, ...],
    phenotype: tuple[str, ...] | None,
    used: int,
    nodes: int,
    wraps: int,
    depth: int,
    invalid: bool,
    reason: str | None,
) -> MappingResult:
    """Build Morales-style counters for a mapping outcome."""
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
