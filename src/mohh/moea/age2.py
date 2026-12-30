"""AGE-MOEA2 registration built on the shared pymoo adapter."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pymoo.core.crossover import Crossover  # type: ignore[import-untyped]
from pymoo.core.mutation import Mutation  # type: ignore[import-untyped]
from pymoo.core.sampling import Sampling  # type: ignore[import-untyped]
from pymoo.operators.sampling.rnd import PermutationRandomSampling  # type: ignore[import-untyped]

from mohh.moea.pymoo_adapter import MoeaCapabilities, PymooMoeaAdapter, PymooRunConfig

if TYPE_CHECKING:
    from mohh.moea.registry import MoeaRegistry


AGEMOEA2_CAPABILITIES = MoeaCapabilities(
    name="agemoea2",
    representations=("permutation",),
    min_objectives=2,
    supports_checkpoints=True,
)


def _build_agemoea2(
    config: PymooRunConfig,
    sampling: Sampling,
    crossover: Crossover,
    mutation: Mutation,
) -> Any:
    from pymoo.algorithms.moo.age2 import AGEMOEA2  # type: ignore[import-untyped]
    options = {}
    if config.population_size is not None:
        options["pop_size"] = config.population_size
    return AGEMOEA2(
        sampling=sampling,
        crossover=crossover,
        mutation=mutation,
        **options,
    )


def agemoea2_adapter(
    config: PymooRunConfig,
    crossover: Crossover,
    mutation: Mutation,
    sampling: Sampling | None = None,
) -> PymooMoeaAdapter:
    return PymooMoeaAdapter(
        AGEMOEA2_CAPABILITIES,
        config,
        _build_agemoea2,
        crossover,
        mutation,
        sampling if sampling is not None else PermutationRandomSampling(),
        batch_evaluation=True,
    )


def agemoea2_registry() -> "MoeaRegistry":
    from mohh.moea.registry import MoeaRegistration, MoeaRegistry

    return MoeaRegistry().register(
        MoeaRegistration("agemoea2", AGEMOEA2_CAPABILITIES, agemoea2_adapter)
    )
