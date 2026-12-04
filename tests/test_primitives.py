"""Contract tests for trusted grammar primitives."""

import numpy as np
import pytest

from mohh.grammar import interpret_permutation
from mohh.operators.primitives import available_primitives, primitive


def test_builtin_primitives_are_explicit_and_callable():
    assert available_primitives() == ("cx", "pmx", "ox")
    first = np.array([0, 1, 2, 3])
    second = np.array([3, 2, 1, 0])
    children = primitive("cx").implementation(first, second, np.random.default_rng(1))
    assert all(sorted(child.tolist()) == [0, 1, 2, 3] for child in children)


def test_interpreter_rejects_unknown_or_composed_code():
    with pytest.raises(ValueError):
        primitive("eval('bad')")
    with pytest.raises(ValueError):
        interpret_permutation(("cx", "pmx"))
