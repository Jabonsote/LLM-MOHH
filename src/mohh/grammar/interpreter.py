"""Restricted interpretation of mapped primitive names."""

from mohh.operators.primitives import Primitive, primitive


def interpret_permutation(phenotype: tuple[str, ...] | None) -> Primitive:
    """Resolve a one-token permutation phenotype without dynamic execution."""
    if phenotype is None or len(phenotype) != 1:
        raise ValueError("permutation phenotype must contain one primitive")
    return primitive(phenotype[0])
