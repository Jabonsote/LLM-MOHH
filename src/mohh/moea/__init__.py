"""Typed adapters for multiobjective evolutionary algorithms."""

from mohh.moea.checkpoints import MoeaCheckpoint
from mohh.moea.composition import build_moea, default_moea_registry
from mohh.moea.contracts import Moea, MoeaResult
from mohh.moea.initial_population import (
    FixedPopulationSampling,
    fixed_population_sampling,
)
from mohh.moea.moead import MoeadAdapter, MoeadConfig
from mohh.moea.moead_contract import (
    MoeadContractAdapter,
    MoeadRunConfig,
    ParallelMoeadRunConfig,
    parallel_moead_adapter,
)
from mohh.moea.nsga2 import NSGA2Config, nsga2_adapter, nsga2_registry
from mohh.moea.nsga3 import (
    NSGA3_CAPABILITIES,
    NSGA3Config,
    nsga3_adapter,
    nsga3_registry,
)
from mohh.moea.profile import (
    FINAL_BUDGETS,
    FINAL_CROSSOVER_PROBABILITY,
    FINAL_EXPERIMENT_SEEDS,
    FINAL_GENERATIONS,
    FINAL_MUTATION_ID,
    FINAL_MUTATION_PROBABILITY,
    FINAL_N_EXPERIMENTS,
    FINAL_POPULATION_SIZE,
    FINAL_PROFILE_ID,
    FINAL_SEEDS,
    FINAL_SOLVERS,
    canonical_final_budgets_payload,
    canonical_final_evaluators,
    canonical_final_repetitions,
    canonical_moea_parameters,
    final_evaluation_payload,
    moead_profile_payload,
)
from mohh.moea.pymoo_adapter import (
    MoeaCapabilities,
    PymooMoeaAdapter,
    PymooRunConfig,
)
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
    "ParallelMoeadRunConfig",
    "parallel_moead_adapter",
    "MoeadResult",
    "MoeaCapabilities",
    "MoeaRegistration",
    "MoeaRegistry",
    "canonical_moea_parameters",
    "moead_profile_payload",
    "FINAL_EXPERIMENT_SEEDS",
    "FINAL_BUDGETS",
    "FINAL_CROSSOVER_PROBABILITY",
    "FINAL_GENERATIONS",
    "FINAL_MUTATION_ID",
    "FINAL_MUTATION_PROBABILITY",
    "FINAL_N_EXPERIMENTS",
    "FINAL_POPULATION_SIZE",
    "FINAL_PROFILE_ID",
    "FINAL_SEEDS",
    "FINAL_SOLVERS",
    "canonical_final_budgets_payload",
    "canonical_final_evaluators",
    "canonical_final_repetitions",
    "final_evaluation_payload",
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
