"""Population structure metrics without selection or fitness policies."""

from dataclasses import dataclass
from statistics import fmean

from mohh.grammar.mapping_support import MappingResult


@dataclass(frozen=True)
class PopulationStructure:
    population_size: int
    mean_genome_length: float
    max_genome_length: int
    mean_used_codons: float
    mean_nodes: float
    mean_depth: float
    mean_inactive_ratio: float


def measure_population_structure(
    mappings: tuple[MappingResult, ...],
) -> PopulationStructure:
    """Summarize structural growth using individual mapping observations."""
    if not isinstance(mappings, tuple) or not mappings:
        raise ValueError("mappings must not be empty")
    if any(not isinstance(item, MappingResult) for item in mappings):
        raise TypeError("mappings must contain MappingResult values")
    lengths = [len(item.genome) for item in mappings]
    used = [item.used_codons for item in mappings]
    nodes = [item.nodes for item in mappings]
    depths = [item.depth for item in mappings]
    inactive = [
        (len(item.genome) - len(item.unique_codon_positions_used)) / len(item.genome)
        if item.genome
        else 1.0
        for item in mappings
    ]
    return PopulationStructure(
        len(mappings),
        fmean(lengths),
        max(lengths),
        fmean(used),
        fmean(nodes),
        fmean(depths),
        fmean(inactive),
    )
