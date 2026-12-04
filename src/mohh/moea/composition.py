"""Concrete MOEA composition kept outside the registry contract."""

from mohh.moea.nsga2 import NSGA2_CAPABILITIES, nsga2_adapter
from mohh.moea.registry import MoeaRegistration, MoeaRegistry
from mohh.moea.sms import SMS_EMOA_CAPABILITIES, smsemoa_adapter


def default_moea_registry() -> MoeaRegistry:
    """Build the standard registry without mutable global state."""
    return (
        MoeaRegistry()
        .register(MoeaRegistration("nsga2", NSGA2_CAPABILITIES, nsga2_adapter))
        .register(MoeaRegistration("smsemoa", SMS_EMOA_CAPABILITIES, smsemoa_adapter))
    )
