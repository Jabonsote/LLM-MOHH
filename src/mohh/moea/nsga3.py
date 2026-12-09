"""NSGA-III registration built on the shared pymoo adapter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
from pymoo.algorithms.moo.nsga3 import NSGA3  # type: ignore[import-untyped]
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
class NSGA3Config(PymooRunConfig):
    """NSGA-III configuration using the shared pymoo run contract."""

    reference_directions: tuple[tuple[float, ...], ...] = ()


NSGA3_CAPABILITIES = MoeaCapabilities(
    name="nsga3",
    representations=("permutation",),
    min_objectives=2,
    supports_checkpoints=True,
)


def _build_nsga3(
    config: PymooRunConfig,
    sampling: Sampling,
    crossover: Crossover,
    mutation: Mutation,
) -> NSGA3:
    typed = cast(NSGA3Config, config)
    directions = np.asarray(typed.reference_directions, dtype=np.float64)
    if not len(directions):
        raise ValueError("NSGA-III requires reference directions")
    options = {}
    if config.population_size is not None:
        options["pop_size"] = config.population_size
    return NSGA3(
        ref_dirs=directions,
        sampling=sampling,
        crossover=crossover,
        mutation=mutation,
        eliminate_duplicates=config.eliminate_duplicates,
        **options,
    )


def nsga3_adapter(
    config: PymooRunConfig,
    crossover: Crossover,
    mutation: Mutation,
    sampling: Sampling | None = None,
) -> PymooMoeaAdapter:
    """Build NSGA-III through the generic adapter and injected operators."""
    return PymooMoeaAdapter(
        capabilities=NSGA3_CAPABILITIES,
        config=config,
        factory=_build_nsga3,
        crossover=crossover,
        mutation=mutation,
        sampling=sampling if sampling is not None else PermutationRandomSampling(),
    )


def nsga3_registry() -> "MoeaRegistry":
    """Return an isolated registry containing only NSGA-III."""
    from mohh.moea.registry import MoeaRegistration, MoeaRegistry

    return MoeaRegistry().register(
        MoeaRegistration("nsga3", NSGA3_CAPABILITIES, nsga3_adapter, NSGA3Config)
    )
