"""Generic adapter for compatible pymoo algorithms."""

from collections.abc import Callable
from numbers import Integral
from time import perf_counter_ns
from typing import Any

import numpy as np
from pymoo.core.crossover import Crossover  # type: ignore[import-untyped]
from pymoo.core.mutation import Mutation  # type: ignore[import-untyped]
from pymoo.core.sampling import Sampling  # type: ignore[import-untyped]
from pymoo.optimize import minimize  # type: ignore[import-untyped]

from mohh.adapters.pymoo_problem import BatchMQAP, PymooProblem
from mohh.moea.checkpoints import EvaluationBudgetRecorder, MoeaCheckpoint
from mohh.moea.contracts import MoeaResult, validate_seed
from mohh.moea.initial_population import (
    FixedPopulationSampling,
    record_initial_evaluation,
)
from mohh.moea.pymoo_contracts import (
    AlgorithmFactory,
    MoeaCapabilities,
    PymooResult,
    PymooRunConfig,
)
from mohh.problems.contracts import Problem
from mohh.problems.mqap import MQAP

__all__ = [
    "AlgorithmFactory",
    "MoeaCapabilities",
    "PymooMoeaAdapter",
    "PymooResult",
    "PymooRunConfig",
]

ConfigResolver = Callable[[PymooRunConfig, Problem], PymooRunConfig]


class PymooMoeaAdapter:
    """Compose a pymoo algorithm without exposing pymoo to the domain."""

    def __init__(
        self,
        capabilities: MoeaCapabilities,
        config: PymooRunConfig,
        factory: AlgorithmFactory,
        crossover: Crossover,
        mutation: Mutation,
        sampling: Sampling,
        resolve: ConfigResolver | None = None,
        batch_evaluation: bool = False,
    ) -> None:
        self.capabilities = capabilities
        self.config = config
        self.factory = factory
        self.crossover = crossover
        self.mutation = mutation
        self.sampling = sampling
        self.resolve = resolve
        self.batch_evaluation = batch_evaluation

    def run(self, problem: Problem, seed: int, initial_population=None) -> MoeaResult:
        """Run the configured pymoo algorithm and translate its result.

        Validates the seed and the problem against the declared capabilities,
        records checkpoints when evaluation budgets are configured, and raises
        ``RuntimeError`` when pymoo reports an inconsistent final state.
        """
        validate_seed(seed)
        self.capabilities.validate(problem)
        config = self.resolve(self.config, problem) if self.resolve else self.config
        setup_started = perf_counter_ns()
        pymoo_problem = (
            BatchMQAP(problem)
            if self.batch_evaluation and isinstance(problem, MQAP)
            else PymooProblem(problem)
        )
        sampling = (
            FixedPopulationSampling(initial_population)
            if initial_population is not None
            else self.sampling
        )
        initial_objectives = (
            np.asarray(
                pymoo_problem.evaluate(initial_population, return_values_of="F"),
                dtype=np.float64,
            )
            if initial_population is not None
            else None
        )
        algorithm = self.factory(config, sampling, self.crossover, self.mutation)
        record_initial_evaluation(algorithm)
        adapter_setup_ns = perf_counter_ns() - setup_started
        solve_started = perf_counter_ns()
        checkpoint_recorder = (
            EvaluationBudgetRecorder(
                config.evaluation_budgets, _effective_population(algorithm)
            )
            if config.evaluation_budgets
            else None
        )
        run_options = {"seed": seed, "verbose": False}
        if checkpoint_recorder is not None:
            run_options["callback"] = checkpoint_recorder
        result = minimize(
            pymoo_problem,
            algorithm,
            ("n_gen", config.generations),
            **run_options,
        )
        pymoo_run_ns = perf_counter_ns() - solve_started
        recorder = result.algorithm.evaluator.callback
        return _translate_result(
            result,
            config,
            seed,
            recorder,
            adapter_setup_ns,
            pymoo_run_ns,
            () if checkpoint_recorder is None else checkpoint_recorder.results(),
            initial_population,
            initial_objectives,
        )


def _effective_population(algorithm: Any) -> int:
    """Read the population size pymoo resolved, including its own defaults."""
    size = getattr(algorithm, "pop_size", None)
    if isinstance(size, bool) or not isinstance(size, Integral) or size < 1:
        raise RuntimeError("pymoo returned an invalid population size")
    return int(size)


def _translate_result(
    result: PymooResult,
    config: PymooRunConfig,
    seed: int,
    recorder: Any | None = None,
    adapter_setup_ns: int | None = None,
    pymoo_run_ns: int | None = None,
    checkpoints: tuple[MoeaCheckpoint, ...] = (),
    initial_population: np.ndarray | None = None,
    initial_objectives: np.ndarray | None = None,
) -> MoeaResult:
    """Translate pymoo's final state into the domain result contract."""
    if result.F is None or result.X is None:
        raise RuntimeError("pymoo returned no final solutions")
    internal_generations = _counter(result.algorithm.n_gen, "generation")
    evaluations = _counter(result.algorithm.evaluator.n_eval, "evaluation")
    population_size = len(result.algorithm.pop)
    if population_size < 1:
        raise RuntimeError("pymoo returned an empty population")
    population_get = getattr(result.algorithm.pop, "get", None)
    final_decisions = population_get("X") if callable(population_get) else None
    return MoeaResult(
        front=np.asarray(result.F, dtype=np.float64),
        solutions=np.asarray(result.X),
        evaluations=evaluations,
        generations=internal_generations,
        requested_generations=config.generations,
        completed_generations=max(0, internal_generations - 1),
        population_size=population_size,
        seed=seed,
        status="completed",
        initial_population=(
            np.asarray(initial_population)
            if initial_population is not None
            else (None if recorder is None else recorder.solutions)
        ),
        initial_objectives=(
            initial_objectives
            if initial_population is not None
            else (None if recorder is None else recorder.objectives)
        ),
        adapter_setup_ns=adapter_setup_ns,
        pymoo_run_ns=pymoo_run_ns,
        checkpoints=checkpoints,
        final_population=(
            None if final_decisions is None else np.asarray(final_decisions)
        ),
    )


def _counter(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise RuntimeError(f"pymoo returned an invalid {name} counter")
    result = int(value)
    if result < 0:
        raise RuntimeError(f"pymoo returned a negative {name} counter")
    return result
