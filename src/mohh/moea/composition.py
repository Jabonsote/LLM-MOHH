"""Concrete MOEA composition kept outside the registry contract."""

import os

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.configuration.models import ComponentConfig
from mohh.moea.age2 import AGEMOEA2_CAPABILITIES, agemoea2_adapter
from mohh.moea.contracts import Moea
from mohh.moea.moead_contract import (
    MoeadRunConfig,
    ParallelMoeadRunConfig,
    moead_adapter,
    parallel_moead_adapter,
)
from mohh.moea.mutation import profile_mutation
from mohh.moea.nsga2 import NSGA2_CAPABILITIES, nsga2_adapter
from mohh.moea.nsga3 import (
    NSGA3_CAPABILITIES,
    NSGA3Config,
    nsga3_adapter,
)
from mohh.moea.pymoo_adapter import MoeaCapabilities
from mohh.moea.registry import MoeaRegistration, MoeaRegistry
from mohh.moea.rvea import RVEA_CAPABILITIES, RVEARunConfig, rvea_adapter
from mohh.moea.sms import SMS_EMOA_CAPABILITIES, smsemoa_adapter
from mohh.operators import OperatorRegistry, default_operator_registry

MOEAD_CAPABILITIES = MoeaCapabilities(
    name="moead",
    representations=("permutation",),
    min_objectives=2,
    supports_checkpoints=True,
)
PARALLEL_MOEAD_CAPABILITIES = MoeaCapabilities(
    name="parallel_moead",
    representations=("permutation",),
    min_objectives=2,
    supports_checkpoints=True,
)


def default_moea_registry() -> MoeaRegistry:
    """Build the standard registry without mutable global state."""
    return (
        MoeaRegistry()
        .register(
            MoeaRegistration("moead", MOEAD_CAPABILITIES, moead_adapter, MoeadRunConfig)
        )
        .register(
            MoeaRegistration(
                "parallel_moead",
                PARALLEL_MOEAD_CAPABILITIES,
                parallel_moead_adapter,
                ParallelMoeadRunConfig,
            )
        )
        .register(MoeaRegistration("nsga2", NSGA2_CAPABILITIES, nsga2_adapter))
        .register(MoeaRegistration("agemoea2", AGEMOEA2_CAPABILITIES, agemoea2_adapter))
        .register(
            MoeaRegistration("nsga3", NSGA3_CAPABILITIES, nsga3_adapter, NSGA3Config)
        )
        .register(MoeaRegistration("smsemoa", SMS_EMOA_CAPABILITIES, smsemoa_adapter))
        .register(
            MoeaRegistration("rvea", RVEA_CAPABILITIES, rvea_adapter, RVEARunConfig)
        )
    )


def active_moea_registry(registry: MoeaRegistry | None = None) -> MoeaRegistry:
    """Return the injected registry or the defaults extended by the environment.

    ``MOHH_MOEA_MODULES`` is a colon-separated list of importable modules; each
    module must expose ``register(registry) -> MoeaRegistry`` so users add
    algorithms without editing the core.
    """
    if registry is not None:
        return registry
    selected = default_moea_registry()
    modules = os.environ.get("MOHH_MOEA_MODULES", "").strip()
    if not modules:
        return selected
    import importlib

    for name in modules.split(":"):
        if name.strip():
            extension = importlib.import_module(name.strip())
            selected = extension.register(selected)
    return selected


def build_moea(
    operator: ComponentConfig,
    moea: ComponentConfig,
    *,
    operator_registry: OperatorRegistry | None = None,
    moea_registry: MoeaRegistry | None = None,
) -> Moea:
    """Build a configured MOEA from injected registries."""
    operators = (
        operator_registry
        if operator_registry is not None
        else default_operator_registry()
    )
    registry = active_moea_registry(moea_registry)
    crossover = PermutationCrossover(operators.pair(operator.name))
    parameters = moea.parameters or {}
    mutation = profile_mutation(
        parameters.get("mutation_enabled", False),
        parameters.get("mutation_probability", 0.0),
    )
    return registry.build_from_parameters(
        moea.name,
        parameters,
        crossover,
        mutation,
    )
