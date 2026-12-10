"""Deterministic functional checks for trusted mapped GE operators."""

import numpy as np

from mohh.characterization.semantic_contracts import ParentPair
from mohh.characterization.semantic_runtime import observe_call
from mohh.grammar.interpreter import interpret_permutation
from mohh.operators.primitives import PrimitiveRegistry

_VALIDATION_PAIR = ParentPair((0, 1, 2, 3), (3, 2, 1, 0))


def is_functionally_valid(
    phenotype: tuple[str, ...] | None,
    registry: PrimitiveRegistry | None = None,
) -> bool:
    """Check that a trusted phenotype returns permutations and preserves parents."""
    try:
        operator = interpret_permutation(phenotype, registry)
        record = observe_call(
            "ge-candidate",
            operator.implementation,
            _VALIDATION_PAIR,
            pair_index=0,
            repetition=0,
            rng=np.random.default_rng(0),
        )
    except (TypeError, ValueError, KeyError):
        return False
    return record.error is None and all(record.valid)
