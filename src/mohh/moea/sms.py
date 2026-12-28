"""SMS-EMOA adapter built on pymoo's native survival implementation."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from pymoo.algorithms.moo.sms import SMSEMOA  # type: ignore[import-untyped]
from pymoo.core.crossover import Crossover  # type: ignore[import-untyped]
from pymoo.core.mutation import Mutation  # type: ignore[import-untyped]
from pymoo.core.sampling import Sampling  # type: ignore[import-untyped]
from pymoo.operators.sampling.rnd import PermutationRandomSampling  # type: ignore[import-untyped]

from mohh.moea.pymoo_adapter import MoeaCapabilities, PymooMoeaAdapter, PymooRunConfig

if TYPE_CHECKING:
    from mohh.moea.registry import MoeaRegistry


@dataclass(frozen=True)
class SMSEMOAConfig(PymooRunConfig):
    """SMS-EMOA configuration using the common population budget."""


SMS_EMOA_CAPABILITIES = MoeaCapabilities(
    name="smsemoa",
    representations=("permutation",),
    min_objectives=2,
    supports_checkpoints=True,
)


def _build_smsemoa(
    config: PymooRunConfig,
    sampling: Sampling,
    crossover: Crossover,
    mutation: Mutation,
) -> SMSEMOA:
    options = {}
    if config.population_size is not None:
        options["pop_size"] = config.population_size
    return SMSEMOA(
        sampling=sampling,
        crossover=crossover,
        mutation=mutation,
        **options,
    )


def smsemoa_adapter(
    config: PymooRunConfig,
    crossover: Crossover,
    mutation: Mutation,
    sampling: Sampling | None = None,
) -> PymooMoeaAdapter:
    """Build the SMS-EMOA adapter, defaulting to permutation sampling."""
    return PymooMoeaAdapter(
        SMS_EMOA_CAPABILITIES,
        config,
        _build_smsemoa,
        crossover,
        mutation,
        sampling if sampling is not None else PermutationRandomSampling(),
        batch_evaluation=True,
    )


def smsemoa_registry() -> "MoeaRegistry":
    """Return pymoo's native SMS-EMOA registration."""
    from mohh.moea.registry import MoeaRegistration, MoeaRegistry

    return MoeaRegistry().register(
        MoeaRegistration("smsemoa", SMS_EMOA_CAPABILITIES, smsemoa_adapter)
    )
