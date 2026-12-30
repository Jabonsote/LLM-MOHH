"""NSGA-III registration built on the shared pymoo adapter."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, cast

import numpy as np
from pymoo.algorithms.moo.nsga3 import NSGA3  # type: ignore[import-untyped]
from pymoo.core.crossover import Crossover  # type: ignore[import-untyped]
from pymoo.core.mutation import Mutation  # type: ignore[import-untyped]
from pymoo.core.sampling import Sampling  # type: ignore[import-untyped]
from pymoo.operators.sampling.rnd import PermutationRandomSampling  # type: ignore[import-untyped]

from mohh.moea.profile import MOEAD_POPULATION_SIZE
from mohh.moea.pymoo_adapter import (
    MoeaCapabilities,
    PymooMoeaAdapter,
    PymooRunConfig,
)
from mohh.moea.reference_directions import effective_reference_directions
from mohh.problems.contracts import Problem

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


def _resolve_nsga3(config: PymooRunConfig, problem: Problem) -> PymooRunConfig:
    """Default to the canonical Riesz-energy directions of MOEA/D."""
    typed = cast(NSGA3Config, config)
    if typed.reference_directions:
        return config
    directions = effective_reference_directions(
        "energy",
        problem.n_obj,
        population_size=typed.population_size or MOEAD_POPULATION_SIZE,
    )
    return replace(typed, reference_directions=tuple(map(tuple, directions.tolist())))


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
        resolve=_resolve_nsga3,
        batch_evaluation=True,
    )


def nsga3_registry() -> "MoeaRegistry":
    """Return an isolated registry containing only NSGA-III."""
    from mohh.moea.registry import MoeaRegistration, MoeaRegistry

    return MoeaRegistry().register(
        MoeaRegistration("nsga3", NSGA3_CAPABILITIES, nsga3_adapter, NSGA3Config)
    )
