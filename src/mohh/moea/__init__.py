"""Typed adapters for multiobjective evolutionary algorithms."""

from mohh.moea.checkpoints import MoeaCheckpoint
from mohh.moea.composition import build_moea, default_moea_registry
from mohh.moea.contracts import Moea, MoeaResult
from mohh.moea.initial_population import (
    FixedPopulationSampling,
    fixed_population_sampling,
)
from mohh.moea.moead import MoeadAdapter, MoeadConfig
from mohh.moea.moead_contract import MoeadContractAdapter, MoeadRunConfig
from mohh.moea.nsga2 import NSGA2Config, nsga2_adapter, nsga2_registry
from mohh.moea.nsga3 import (
    NSGA3_CAPABILITIES,
    NSGA3Config,
    nsga3_adapter,
    nsga3_registry,
)
from mohh.moea.profile import (
    FINAL_EXPERIMENT_SEEDS,
    canonical_moea_parameters,
    moead_profile_payload,
)
from mohh.moea.pymoo_adapter import (
    MoeaCapabilities,
    PymooMoeaAdapter,
    PymooRunConfig,
)
from mohh.moea.reference_directions import SafeASFDecomposition
from mohh.moea.registry import MoeaRegistration, MoeaRegistry
from mohh.moea.rvea import RVEA_CAPABILITIES, RVEARunConfig, rvea_adapter, rvea_registry
from mohh.moea.sms import SMSEMOAConfig, smsemoa_adapter, smsemoa_registry

MoeadResult = MoeaResult

__all__ = [
    "Moea",
    "MoeaResult",
    "MoeaCheckpoint",
    "FixedPopulationSampling",
    "fixed_population_sampling",
    "MoeadAdapter",
    "MoeadConfig",
    "MoeadContractAdapter",
    "MoeadRunConfig",
    "MoeadResult",
    "MoeaCapabilities",
    "MoeaRegistration",
    "MoeaRegistry",
    "SafeASFDecomposition",
    "canonical_moea_parameters",
    "moead_profile_payload",
    "FINAL_EXPERIMENT_SEEDS",
    "default_moea_registry",
    "build_moea",
    "NSGA2Config",
    "PymooMoeaAdapter",
    "PymooRunConfig",
    "nsga2_adapter",
    "nsga2_registry",
    "NSGA3_CAPABILITIES",
    "NSGA3Config",
    "nsga3_adapter",
    "nsga3_registry",
    "SMSEMOAConfig",
    "smsemoa_adapter",
    "smsemoa_registry",
    "RVEA_CAPABILITIES",
    "RVEARunConfig",
    "rvea_adapter",
    "rvea_registry",
]
