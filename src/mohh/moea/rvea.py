"""RVEA registration built on the shared pymoo adapter."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, cast

import numpy as np
from pymoo.algorithms.moo.rvea import RVEA  # type: ignore[import-untyped]
from pymoo.core.crossover import Crossover  # type: ignore[import-untyped]
from pymoo.core.duplicate import NoDuplicateElimination  # type: ignore[import-untyped]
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


class _RVEAWithDuplicateFallback(RVEA):
    """Keep generation budgets reachable when unique offspring run out."""

    def _infill(self):
        offspring = super()._infill()
        if offspring is not None:
            return offspring

        self.termination.force_termination = False
        duplicate_elimination = self.mating.eliminate_duplicates
        self.mating.eliminate_duplicates = NoDuplicateElimination()
        try:
            return self.mating.do(
                self.problem,
                self.pop,
                self.n_offsprings,
                algorithm=self,
                random_state=self.random_state,
            )
        finally:
            self.mating.eliminate_duplicates = duplicate_elimination


def _build_rvea(
    config: PymooRunConfig,
    sampling: Sampling,
    crossover: Crossover,
    mutation: Mutation,
) -> RVEA:
    typed = cast(RVEARunConfig, config)
    directions = np.asarray(typed.reference_directions, dtype=np.float64)
    options = {}
    if config.population_size is not None:
        options["pop_size"] = config.population_size
    return _RVEAWithDuplicateFallback(
        ref_dirs=directions,
        alpha=typed.alpha,
        adapt_freq=typed.adapt_freq,
        sampling=sampling,
        crossover=crossover,
        mutation=mutation,
        eliminate_duplicates=config.eliminate_duplicates,
        **options,
    )


def _resolve_rvea(config: PymooRunConfig, problem: Problem) -> PymooRunConfig:
    """Default to the canonical Riesz-energy directions of MOEA/D."""
    typed = cast(RVEARunConfig, config)
    if typed.reference_directions:
        return config
    directions = effective_reference_directions(
        "energy",
        problem.n_obj,
        population_size=typed.population_size or MOEAD_POPULATION_SIZE,
    )
    return replace(typed, reference_directions=tuple(map(tuple, directions.tolist())))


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
        resolve=_resolve_rvea,
        batch_evaluation=True,
    )


def rvea_registry() -> "MoeaRegistry":
    """Return an isolated registry containing only RVEA."""
    from mohh.moea.registry import MoeaRegistration, MoeaRegistry

    return MoeaRegistry().register(
        MoeaRegistration("rvea", RVEA_CAPABILITIES, rvea_adapter, RVEARunConfig)
    )
