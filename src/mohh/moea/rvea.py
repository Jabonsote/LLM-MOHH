"""RVEA registration built on the shared pymoo adapter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
from pymoo.algorithms.moo.rvea import RVEA  # type: ignore[import-untyped]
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
class RVEARunConfig(PymooRunConfig):
    """RVEA configuration using the shared pymoo run contract."""

    reference_directions: tuple[tuple[float, ...], ...] = ()
    alpha: float = 2.0
    adapt_freq: float = 0.1


RVEA_CAPABILITIES = MoeaCapabilities(
    name="rvea",
    representations=("permutation",),
    min_objectives=2,
    supports_checkpoints=True,
)


def _build_rvea(
    config: PymooRunConfig,
    sampling: Sampling,
    crossover: Crossover,
    mutation: Mutation,
) -> RVEA:
    typed = cast(RVEARunConfig, config)
    directions = np.asarray(typed.reference_directions, dtype=np.float64)
    if not len(directions):
        raise ValueError("RVEA requires reference directions")
    options = {}
    if config.population_size is not None:
        options["pop_size"] = config.population_size
    return RVEA(
        ref_dirs=directions,
        alpha=typed.alpha,
        adapt_freq=typed.adapt_freq,
        sampling=sampling,
        crossover=crossover,
        mutation=mutation,
        eliminate_duplicates=config.eliminate_duplicates,
        **options,
    )


def rvea_adapter(
    config: PymooRunConfig,
    crossover: Crossover,
    mutation: Mutation,
    sampling: Sampling | None = None,
) -> PymooMoeaAdapter:
    """Build RVEA through the generic adapter and injected operators."""
    return PymooMoeaAdapter(
        capabilities=RVEA_CAPABILITIES,
        config=config,
        factory=_build_rvea,
        crossover=crossover,
        mutation=mutation,
        sampling=sampling if sampling is not None else PermutationRandomSampling(),
    )


def rvea_registry() -> "MoeaRegistry":
    """Return an isolated registry containing only RVEA."""
    from mohh.moea.registry import MoeaRegistration, MoeaRegistry

    return MoeaRegistry().register(
        MoeaRegistration("rvea", RVEA_CAPABILITIES, rvea_adapter, RVEARunConfig)
    )
