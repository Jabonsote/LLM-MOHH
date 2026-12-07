"""Deterministic initial cohorts and safe variation adapters for final runs."""

from __future__ import annotations

import hashlib
import json
from collections.abc import MutableMapping
from math import comb

import numpy as np
from numpy.typing import NDArray
from pymoo.core.mutation import Mutation  # type: ignore[import-untyped]
from pymoo.core.sampling import Sampling  # type: ignore[import-untyped]
from pymoo.operators.sampling.rnd import PermutationRandomSampling  # type: ignore[import-untyped]

from mohh.adapters.pymoo_problem import PymooProblem
from mohh.experiments.final_run_config import FinalRunConfig, FinalRunEvaluator
from mohh.moea.initial_population import fixed_population_sampling as _fixed_sampling
from mohh.moea.mutation import NoMutation, SwapMutation
from mohh.moea.pymoo_contracts import PymooRunConfig
from mohh.problems.contracts import Problem

InitialPopulationCache = MutableMapping[tuple[object, ...], NDArray[np.int64]]


def initial_population(
    config: FinalRunConfig,
    cache: InitialPopulationCache,
    evaluator: FinalRunEvaluator,
    algorithm: PymooRunConfig,
    evaluator_id: str,
    instance_id: str,
    problem: Problem,
    repetition: int,
    seed: int,
) -> tuple[NDArray[np.int64], str, int]:
    """Reuse the same sampled cohort for declared paired comparisons."""
    size = _population_size(algorithm, problem.n_obj)
    scope: tuple[object, ...] = (
        instance_id,
        repetition,
        seed,
        size,
        config.sampling_configuration_id,
    )
    sampling_seed = seed
    if not config.paired_initial_population:
        scope += (evaluator_id, evaluator.mutation_id, evaluator.crossover_probability)
        sampling_seed = _derived_seed(scope)
    if scope not in cache:
        cache[scope] = _sample_population(
            problem, size, sampling_seed, config.sampling_configuration_id
        )
    group = "initial-population:" + _group_hash(scope)
    return cache[scope], group, sampling_seed


def fixed_population_sampling(population: NDArray[np.int64]) -> Sampling:
    """Compatibility wrapper for the shared MOEA fixed sampler."""
    return _fixed_sampling(population)


def make_mutation(definition: FinalRunEvaluator) -> Mutation:
    if definition.mutation_id == "swap":
        return SwapMutation(definition.mutation_probability)
    if definition.mutation_id == "none" and definition.mutation_probability == 0:
        return NoMutation()
    raise ValueError(f"unsupported final evaluation mutation: {definition.mutation_id}")


def _population_size(config: PymooRunConfig, objective_count: int) -> int:
    size = config.population_size
    if size is not None:
        return size
    partitions = getattr(config, "partitions", None)
    if type(partitions) is not int:
        raise ValueError("cannot determine evaluator population size")
    return comb(partitions + objective_count - 1, objective_count - 1)


def _sample_unique(problem: Problem, size: int, seed: int) -> NDArray[np.int64]:
    pymoo_problem = PymooProblem(problem)
    random_state = np.random.default_rng(seed)
    sampler = PermutationRandomSampling()
    selected: list[NDArray[np.int64]] = []
    seen: set[tuple[int, ...]] = set()
    for _ in range(size * 100):
        batch = sampler.do(pymoo_problem, size, random_state=random_state)
        for row in np.asarray(batch.get("X"), dtype=np.int64):
            identity = tuple(int(value) for value in row)
            if identity not in seen:
                selected.append(row.copy())
                seen.add(identity)
                if len(selected) == size:
                    return np.stack(selected)
    raise ValueError(
        f"could not sample {size} unique permutations for {problem.n_var} items"
    )


def _sample_population(
    problem: Problem, size: int, seed: int, configuration_id: str
) -> NDArray[np.int64]:
    """Create a seeded cohort using the declared permutation sampling profile.

    The Morales profile matches its random-key decoding, but not its historical
    initialization RNG sequence, which was generated before per-run seeding.
    """
    if configuration_id == "morales-random-keys-seeded-v1":
        keys = np.random.RandomState(seed).random_sample((size, problem.n_var))
        return np.argsort(keys, axis=1, kind="stable").astype(np.int64)
    if configuration_id == "permutation-random-unique-v1":
        return _sample_unique(problem, size, seed)
    raise ValueError(f"unsupported initial population sampler: {configuration_id}")


def _group_hash(scope: tuple[object, ...]) -> str:
    return hashlib.sha256(_scope_bytes(scope)).hexdigest()


def _derived_seed(scope: tuple[object, ...]) -> int:
    """Derive independent, reproducible sampling streams from the declared scope."""
    return int.from_bytes(hashlib.sha256(_scope_bytes(scope)).digest()[:4], "big")


def _scope_bytes(scope: tuple[object, ...]) -> bytes:
    return json.dumps(scope, separators=(",", ":"), ensure_ascii=True).encode()
