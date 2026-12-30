"""MOEA/D adapter with an explicit profile and zero-safe ASF."""

from multiprocessing import Pool
from time import perf_counter_ns
from typing import Any

import numpy as np
from pymoo.algorithms.moo.moead import MOEAD  # type: ignore[import-untyped]
from pymoo.core.crossover import Crossover  # type: ignore[import-untyped]
from pymoo.core.mutation import Mutation  # type: ignore[import-untyped]
from pymoo.core.sampling import Sampling  # type: ignore[import-untyped]
from pymoo.decomposition.asf import ASF  # type: ignore[import-untyped]
from pymoo.operators.sampling.rnd import PermutationRandomSampling  # type: ignore[import-untyped]
from pymoo.optimize import minimize  # type: ignore[import-untyped]
from pymoo.parallelization.starmap import StarmapParallelization  # type: ignore[import-untyped]

from mohh.moea.checkpoints import EvaluationBudgetRecorder
from mohh.moea.contracts import MoeaResult, validate_seed
from mohh.moea.initial_population import (
    FixedPopulationSampling,
    record_initial_evaluation,
)
from mohh.moea.moead_config import MoeadConfig
from mohh.moea.reference_directions import (
    effective_reference_directions,
)

__all__ = ["MoeadAdapter", "MoeadConfig"]


class MoeadAdapter:
    """Run MOEA/D for a pymoo-compatible problem and injected operators."""

    def __init__(
        self,
        crossover: Crossover,
        mutation: Mutation,
        sampling: Sampling | None = None,
        algorithm_class: type[MOEAD] = MOEAD,
        parallel_processes: int = 1,
    ):
        self.crossover = crossover
        self.mutation = mutation
        self.sampling = (
            sampling if sampling is not None else PermutationRandomSampling()
        )
        self.algorithm_class = algorithm_class
        self.parallel_processes = parallel_processes

    def run(
        self, problem: Any, config: MoeadConfig, seed: int, initial_population=None
    ) -> MoeaResult:
        """Run MOEA/D and translate the pymoo result into the domain contract.

        Reference directions are derived from ``config``; ``ValueError`` is
        raised for an invalid seed or a neighborhood larger than the available
        directions.
        """
        validate_seed(seed)
        if self.parallel_processes < 1:
            raise ValueError("parallel_processes must be positive")
        pool = None
        if self.parallel_processes > 1:
            pool = Pool(processes=self.parallel_processes)
            problem.elementwise_runner = StarmapParallelization(pool.starmap)
        setup_started = perf_counter_ns()
        directions = effective_reference_directions(
            config.direction_method,
            problem.n_obj,
            config.partitions,
            config.population_size,
        )
        if config.neighbors > len(directions):
            raise ValueError(
                "neighbors cannot exceed the number of reference directions "
                f"({len(directions)})"
            )
        sampling = (
            FixedPopulationSampling(initial_population)
            if initial_population is not None
            else self.sampling
        )
        initial_objectives = (
            np.asarray(
                [problem.evaluate(row) for row in initial_population],
                dtype=np.float64,
            )
            if initial_population is not None
            else None
        )
        algorithm = self.algorithm_class(
            ref_dirs=directions,
            n_neighbors=config.neighbors,
            prob_neighbor_mating=config.prob_neighbor_mating,
            decomposition=ASF(),
            sampling=sampling,
            crossover=self.crossover,
            mutation=self.mutation,
        )
        record_initial_evaluation(algorithm)
        adapter_setup_ns = perf_counter_ns() - setup_started
        solve_started = perf_counter_ns()
        checkpoint_recorder = (
            EvaluationBudgetRecorder(
                config.evaluation_budgets, population_size=len(directions)
            )
            if config.evaluation_budgets
            else None
        )
        run_options = {"seed": seed, "verbose": False}
        if checkpoint_recorder is not None:
            run_options["callback"] = checkpoint_recorder
        try:
            result = minimize(
                problem, algorithm, ("n_gen", config.generations), **run_options
            )
        finally:
            if pool is not None:
                pool.close()
                pool.join()
        pymoo_run_ns = perf_counter_ns() - solve_started
        internal_generations = int(result.algorithm.n_gen)
        recorder = result.algorithm.evaluator.callback
        return MoeaResult(
            front=np.asarray(result.F, dtype=np.float64),
            solutions=np.asarray(result.X, dtype=np.int64),
            evaluations=int(result.algorithm.evaluator.n_eval),
            generations=internal_generations,
            requested_generations=config.generations,
            completed_generations=max(0, internal_generations - 1),
            population_size=int(len(result.algorithm.pop)),
            seed=seed,
            status="completed",
            initial_population=(
                np.asarray(initial_population)
                if initial_population is not None
                else recorder.solutions
            ),
            initial_objectives=(
                initial_objectives
                if initial_population is not None
                else recorder.objectives
            ),
            adapter_setup_ns=adapter_setup_ns,
            pymoo_run_ns=pymoo_run_ns,
            checkpoints=(
                () if checkpoint_recorder is None else checkpoint_recorder.results()
            ),
            final_population=np.asarray(result.algorithm.pop.get("X")),
        )
