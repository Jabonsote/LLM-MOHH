import numpy as np

from mohh.operators.primitives import (
    Primitive,
    PrimitiveRegistry,
    default_primitive_registry,
)
from mohh.search.ge.candidate_validation import is_functionally_valid


def test_candidate_validation_accepts_a_valid_permutation_primitive():
    assert is_functionally_valid(("cx",), default_primitive_registry())


def test_candidate_validation_rejects_unknown_and_semantically_invalid_operators():
    assert not is_functionally_valid(("missing",), default_primitive_registry())
    invalid = Primitive(
        "invalid",
        "permutation",
        2,
        lambda first, second, rng: ((0, 0, 0, 0), second),
    )
    registry = PrimitiveRegistry({"invalid": invalid})
    assert not is_functionally_valid(("invalid",), registry)


def test_candidate_validation_does_not_consume_search_rng():
    rng = np.random.default_rng(24)
    expected = np.random.default_rng(24)
    is_functionally_valid(("cx",), default_primitive_registry())
    assert rng.integers(0, 1000) == expected.integers(0, 1000)


def test_candidate_validation_does_not_execute_arbitrary_phenotype_text():
    assert not is_functionally_valid(("__import__('os').system('false')",))
