"""Independent identity contracts; not a scientific regression test."""

import pytest

from mohh.identity import config_id


def test_key_order_is_irrelevant():
    assert config_id({"seed": 42, "budget": 10}) == config_id(
        {"budget": 10, "seed": 42}
    )


def test_seed_and_list_order_are_significant():
    assert config_id({"seed": 42}) != config_id({"seed": 43})
    assert config_id({"instances": ["a", "b"]}) != config_id({"instances": ["b", "a"]})


@pytest.mark.parametrize("value", [1.0, float("nan"), {1: "bad"}, {"bad": (1, 2)}])
def test_unsupported_values_are_rejected(value):
    with pytest.raises(ValueError):
        config_id({"value": value})
