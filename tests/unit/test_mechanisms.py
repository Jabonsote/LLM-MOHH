"""Mechanism profiles: defaults, overrides and validation."""

import pytest

from mohh.search.llamea.mechanisms import (
    CLUSTER_PROFILE,
    MINIMAL_PROFILE,
    MechanismProfile,
    resolve_profile,
)


def test_cluster_profile_is_the_default() -> None:
    assert resolve_profile().name == "cluster"
    assert resolve_profile("cluster") is CLUSTER_PROFILE


def test_cluster_profile_enables_the_cluster_mechanisms() -> None:
    settings = CLUSTER_PROFILE.resolved()
    assert settings["operator_memory"] == 12
    assert settings["prior_every"] == 10


def test_minimal_profile_is_empty() -> None:
    assert MINIMAL_PROFILE.resolved() == {}


def test_inline_overrides_win_over_the_profile() -> None:
    settings = CLUSTER_PROFILE.resolved({"operator_memory": 6})
    assert settings["operator_memory"] == 6
    assert settings["prior_every"] == 10


def test_unknown_profile_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown mechanism profile"):
        resolve_profile("nope")


def test_profile_name_is_required() -> None:
    with pytest.raises(ValueError, match="name is required"):
        MechanismProfile(" ")
