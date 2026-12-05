"""Shared, reproducible initial sampling for paired evaluator smoke runs."""

import numpy as np
from pymoo.core.sampling import Sampling
from pymoo.operators.sampling.rnd import PermutationRandomSampling

from mohh.adapters.pymoo_problem import PymooProblem


class FixedPopulationSampling(Sampling):
    """Reuse one immutable sampled cohort across paired MOEA evaluations."""

    def __init__(self, population):
        super().__init__()
        self.population = np.array(population, copy=True)
        self.population.setflags(write=False)

    def _do(self, problem, n_samples, *args, random_state=None, **kwargs):
        if n_samples != len(self.population):
            raise ValueError("paired MOEAs requested different initial sizes")
        return np.array(self.population, copy=True)


def paired_permutation_sampling(problem, seed, population_size):
    """Sample once with the declared seed for use by multiple evaluators."""
    sampled = PermutationRandomSampling().do(
        PymooProblem(problem),
        population_size,
        random_state=np.random.default_rng(seed),
    )
    return FixedPopulationSampling(sampled.get("X"))
