"""Contract tests for trusted grammar primitives."""

import numpy as np
import pytest

from mohh.grammar import interpret_permutation
from mohh.operators.primitives import (
    Primitive,
    PrimitiveRegistry,
    available_primitives,
    primitive,
)


def test_builtin_primitives_are_explicit_and_callable():
    assert available_primitives() == ("cx", "pmx", "ox", "uobx", "pbx", "ppx")
    first = np.array([0, 1, 2, 3])
    second = np.array([3, 2, 1, 0])
    children = primitive("cx").implementation(first, second, np.random.default_rng(1))
    assert all(sorted(child.tolist()) == [0, 1, 2, 3] for child in children)


def test_interpreter_rejects_unknown_code_and_supports_safe_composition():
    with pytest.raises(ValueError):
        primitive("eval('bad')")
    operator = interpret_permutation(("cx", "pmx"))
    first = np.array([0, 1, 2, 3])
    second = np.array([3, 2, 1, 0])
    children = operator.implementation(first, second, np.random.default_rng(4))
    assert all(sorted(child.tolist()) == [0, 1, 2, 3] for child in children)


def test_custom_primitive_uses_injected_registry_without_interpreter_changes():
    custom = PrimitiveRegistry().register(primitive("cx"))
    alias = Primitive("alias", "permutation", 2, primitive("pmx").implementation)
    custom = custom.register(alias)
    assert interpret_permutation(("alias",), custom) == alias
    with pytest.raises(ValueError, match="already registered"):
        custom.register(alias)


@pytest.mark.parametrize(
    "factory",
    (
        lambda: Primitive("", "permutation", 2, primitive("cx").implementation),
        lambda: Primitive("x", "", 2, primitive("cx").implementation),
        lambda: Primitive("x", "permutation", 0, primitive("cx").implementation),
        lambda: Primitive("x", "permutation", 2, object()),
    ),
)
def test_primitive_contract_rejects_invalid_definitions(factory):
    with pytest.raises((ValueError, TypeError)):
        factory()


def test_primitive_registry_rejects_non_primitive_registration():
    with pytest.raises(TypeError, match="Primitive"):
        PrimitiveRegistry().register(object())


def test_primitive_registry_validates_initial_entries():
    value = primitive("cx")
    with pytest.raises(ValueError, match="names"):
        PrimitiveRegistry({" ": value})
    with pytest.raises(TypeError, match="Primitives"):
        PrimitiveRegistry({"cx": object()})
    with pytest.raises(ValueError, match="match"):
        PrimitiveRegistry({"alias": value})
