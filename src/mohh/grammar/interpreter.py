"""Restricted interpretation of mapped primitive names and compositions."""

from mohh.operators.morales_grammar import morales_expression_operator
from mohh.operators.permutation import Permutation
from mohh.operators.primitives import Primitive, PrimitiveRegistry, primitive


def interpret_permutation(
    phenotype: tuple[str, ...] | None,
    registry: PrimitiveRegistry | None = None,
) -> Primitive:
    """Resolve trusted primitives, composing them without dynamic execution."""
    if phenotype is None or not phenotype:
        raise ValueError("permutation phenotype must contain primitives")
    if any("(" in token for token in phenotype) or set(phenotype) <= {"x", "y"}:
        return _morales_primitive(" ".join(phenotype))
    resolve = registry.resolve if registry is not None else primitive
    primitives = tuple(resolve(name) for name in phenotype)
    representation = primitives[0].representation
    if any(item.representation != representation for item in primitives):
        raise ValueError("permutation primitives must share a representation")
    if any(item.arity != 2 for item in primitives):
        raise ValueError("permutation primitives must have arity two")
    if len(primitives) == 1:
        return primitives[0]

    def composed(
        first: Permutation, second: Permutation, rng: object
    ) -> tuple[Permutation, Permutation]:
        current_first, current_second = first, second
        for item in primitives:
            current_first, current_second = item.implementation(
                current_first, current_second, rng
            )
        return current_first, current_second

    return Primitive(
        "compose(" + ",".join(item.name for item in primitives) + ")",
        primitives[0].representation,
        primitives[0].arity,
        composed,
    )


def _morales_primitive(expression: str) -> Primitive:
    return Primitive(
        "morales(" + expression + ")",
        "permutation",
        2,
        morales_expression_operator(expression),
    )
