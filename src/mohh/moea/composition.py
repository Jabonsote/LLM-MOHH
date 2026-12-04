"""Concrete MOEA composition kept outside the registry contract."""

from mohh.moea.moead_contract import moead_adapter
from mohh.moea.nsga2 import NSGA2_CAPABILITIES, nsga2_adapter
from mohh.moea.pymoo_adapter import MoeaCapabilities
from mohh.moea.registry import MoeaRegistration, MoeaRegistry
from mohh.moea.sms import SMS_EMOA_CAPABILITIES, smsemoa_adapter

MOEAD_CAPABILITIES = MoeaCapabilities(
    name="moead", representations=("permutation",), min_objectives=2
)


def default_moea_registry() -> MoeaRegistry:
    """Build the standard registry without mutable global state."""
    return (
        MoeaRegistry()
        .register(MoeaRegistration("moead", MOEAD_CAPABILITIES, moead_adapter))
        .register(MoeaRegistration("nsga2", NSGA2_CAPABILITIES, nsga2_adapter))
        .register(MoeaRegistration("smsemoa", SMS_EMOA_CAPABILITIES, smsemoa_adapter))
    )
