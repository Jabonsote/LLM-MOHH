"""Tests for the central, non-global MOEA composition registry."""

from mohh.moea import default_moea_registry


def test_default_registry_composes_independent_adapters():
    registry = default_moea_registry()
    assert registry.names() == ("moead", "nsga2", "smsemoa")
    assert registry.capabilities("moead").name == "moead"
    assert registry.capabilities("nsga2").name == "nsga2"
    assert registry.capabilities("smsemoa").name == "smsemoa"
