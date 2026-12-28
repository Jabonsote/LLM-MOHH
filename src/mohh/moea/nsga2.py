"""NSGA-II registration built on the generic pymoo adapter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from pymoo.algorithms.moo.nsga2 import NSGA2  # type: ignore[import-untyped]
from pymoo.core.crossover import Crossover  # type: ignore[import-untyped]
from pymoo.core.mutation import Mutation  # type: ignore[import-untyped]
from pymoo.core.sampling import Sampling  # type: ignore[import-untyped]
from pymoo.operators.sampling.rnd import PermutationRandomSampling  # type: ignore[import-untyped]

from mohh.moea.pymoo_adapter import (
    MoeaCapabilities,
    PymooMoeaAdapter,
    PymooRunConfig,
)

if TYPE_CHECKING:
    from mohh.moea.registry import MoeaRegistry


@dataclass(frozen=True)
class NSGA2Config(PymooRunConfig):
    """NSGA-II configuration using the shared pymoo run contract."""


NSGA2_CAPABILITIES = MoeaCapabilities(
    name="nsga2",
    representations=("permutation",),
    min_objectives=2,
    supports_constraints=False,
    supports_checkpoints=True,
)


def _build_nsga2(
    config: PymooRunConfig,
    sampling: Sampling,
    crossover: Crossover,
    mutation: Mutation,
) -> NSGA2:
    options = {}
    if config.population_size is not None:
        options["pop_size"] = config.population_size
    return NSGA2(
        sampling=sampling,
        crossover=crossover,
        mutation=mutation,
        eliminate_duplicates=config.eliminate_duplicates,
        **options,
    )


def nsga2_adapter(
    config: PymooRunConfig,
    crossover: Crossover,
    mutation: Mutation,
    sampling: Sampling | None = None,
) -> PymooMoeaAdapter:
    """Build NSGA-II through the generic adapter and injected operators."""
    return PymooMoeaAdapter(
        capabilities=NSGA2_CAPABILITIES,
        config=config,
        factory=_build_nsga2,
        crossover=crossover,
        mutation=mutation,
        sampling=sampling if sampling is not None else PermutationRandomSampling(),
        batch_evaluation=True,
    )


def nsga2_registry() -> "MoeaRegistry":
    """Return an isolated registry containing only NSGA-II."""
    from mohh.moea.registry import MoeaRegistration, MoeaRegistry

    return MoeaRegistry().register(
        MoeaRegistration("nsga2", NSGA2_CAPABILITIES, nsga2_adapter)
    )
