"""Exact and approximate SMS-EMOA adapters built on the shared contract."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from pymoo.algorithms.moo.sms import SMSEMOA  # type: ignore[import-untyped]
from pymoo.core.crossover import Crossover  # type: ignore[import-untyped]
from pymoo.core.mutation import Mutation  # type: ignore[import-untyped]
from pymoo.core.population import Population  # type: ignore[import-untyped]
from pymoo.core.sampling import Sampling  # type: ignore[import-untyped]
from pymoo.core.survival import Survival  # type: ignore[import-untyped]
from pymoo.operators.sampling.rnd import PermutationRandomSampling  # type: ignore[import-untyped]
from pymoo.util.nds.non_dominated_sorting import (  # type: ignore[import-untyped]
    NonDominatedSorting,
)
from pymoo.util.normalization import normalize  # type: ignore[import-untyped]

from mohh.moea.pymoo_adapter import MoeaCapabilities, PymooMoeaAdapter, PymooRunConfig

if TYPE_CHECKING:
    from mohh.moea.registry import MoeaRegistry


@dataclass(frozen=True)
class SMSEMOAConfig(PymooRunConfig):
    """SMS-EMOA configuration using the common population budget."""


@dataclass(frozen=True)
class SMSEMOAApproxConfig(PymooRunConfig):
    """SMS-EMOA with optional approximate HV selection for many objectives."""

    approximate_hv: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        if type(self.approximate_hv) is not bool:
            raise ValueError("approximate_hv must be a boolean")


SMS_EMOA_CAPABILITIES = MoeaCapabilities(
    name="smsemoa",
    representations=("permutation",),
    min_objectives=2,
    supports_checkpoints=True,
)
SMS_EMOA_APPROX_CAPABILITIES = MoeaCapabilities(
    name="smsemoa-approx",
    representations=("permutation",),
    min_objectives=2,
    supports_checkpoints=True,
)


class ApproximateLeastHypervolumeContributionSurvival(Survival):
    """Use PyGMO's official least-contributor approximation above 3 objectives."""

    def __init__(self, enabled: bool) -> None:
        super().__init__(filter_infeasible=True)
        self.enabled = enabled

    @staticmethod
    def _seed(random_state: object) -> int:
        if hasattr(random_state, "integers"):
            return int(random_state.integers(0, 2**32 - 1))
        if hasattr(random_state, "randint"):
            return int(random_state.randint(0, 2**32 - 1))
        return 0

    def _do(
        self,
        problem: object,
        pop: Population,
        *,
        n_survive: int | None = None,
        ideal: np.ndarray | None = None,
        nadir: np.ndarray | None = None,
        random_state: object = None,
        **kwargs: object,
    ) -> Population:
        del kwargs
        F = pop.get("F").astype(float, copy=False)
        if ideal is None:
            ideal = F.min(axis=0)
        if nadir is None:
            nadir = F.max(axis=0)
        _, n_obj = F.shape
        survivors: list[int] = []
        fronts = NonDominatedSorting().do(F, n_stop_if_ranked=n_survive)
        for rank, front_indices in enumerate(fronts):
            front = pop[front_indices]
            front.set("rank", rank)
            if len(survivors) + len(front) > n_survive:
                front_f = normalize(front.get("F"), ideal, nadir)
                ref_point = np.full(n_obj, 1.0 + 10.0)
                while len(survivors) + len(front) > n_survive:
                    if self.enabled and n_obj > 3:
                        import pygmo as pg

                        pg.set_global_rng_seed(self._seed(random_state))
                        remove = pg.hypervolume(front_f).least_contributor(
                            ref_point, hv_algo=pg.bf_approx()
                        )
                    else:
                        from moocore import hv_contributions

                        remove = int(
                            hv_contributions(front_f, ref=ref_point).argmin()
                        )
                    front_f = np.delete(front_f, remove, axis=0)
                    front = np.delete(front, remove)
            survivors.extend(front)
        return Population.create(*survivors)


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


def _build_smsemoa_approx(
    config: SMSEMOAApproxConfig,
    sampling: Sampling,
    crossover: Crossover,
    mutation: Mutation,
) -> SMSEMOA:
    options = {
        "survival": ApproximateLeastHypervolumeContributionSurvival(
            config.approximate_hv
        )
    }
    if config.population_size is not None:
        options["pop_size"] = config.population_size
    return SMSEMOA(sampling=sampling, crossover=crossover, mutation=mutation, **options)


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
    )


def smsemoa_approx_adapter(
    config: SMSEMOAApproxConfig,
    crossover: Crossover,
    mutation: Mutation,
    sampling: Sampling | None = None,
) -> PymooMoeaAdapter:
    """Build SMS-EMOA with approximate HV selection enabled by default."""
    return PymooMoeaAdapter(
        SMS_EMOA_APPROX_CAPABILITIES,
        config,
        _build_smsemoa_approx,
        crossover,
        mutation,
        sampling if sampling is not None else PermutationRandomSampling(),
    )


def smsemoa_registry() -> "MoeaRegistry":
    """Return exact and approximate SMS-EMOA registrations."""
    from mohh.moea.registry import MoeaRegistration, MoeaRegistry

    return MoeaRegistry().register(
        MoeaRegistration("smsemoa", SMS_EMOA_CAPABILITIES, smsemoa_adapter)
    ).register(
        MoeaRegistration(
            "smsemoa-approx",
            SMS_EMOA_APPROX_CAPABILITIES,
            smsemoa_approx_adapter,
            SMSEMOAApproxConfig,
        )
    )
