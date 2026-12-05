"""MOEA/D adapter with a small, explicit experiment contract."""

from dataclasses import dataclass
from time import perf_counter_ns
from typing import Any

import numpy as np
from pymoo.algorithms.moo.moead import MOEAD  # type: ignore[import-untyped]
from pymoo.core.crossover import Crossover  # type: ignore[import-untyped]
from pymoo.core.mutation import Mutation  # type: ignore[import-untyped]
from pymoo.core.sampling import Sampling  # type: ignore[import-untyped]
from pymoo.operators.sampling.rnd import PermutationRandomSampling  # type: ignore[import-untyped]
from pymoo.optimize import minimize  # type: ignore[import-untyped]
from pymoo.util.ref_dirs import get_reference_directions  # type: ignore[import-untyped]

from mohh.moea.checkpoints import EvaluationBudgetRecorder
from mohh.moea.contracts import MoeaResult, validate_seed
from mohh.moea.initial_population import record_initial_evaluation


@dataclass(frozen=True)
class MoeadConfig:
    partitions: int = 3
    neighbors: int = 2
    generations: int = 3
    evaluation_budgets: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        values = (self.partitions, self.neighbors, self.generations)
        if any(
            not isinstance(value, int) or isinstance(value, bool) for value in values
        ):
            raise ValueError("MOEA/D configuration values must be integers")
        if self.partitions < 1:
            raise ValueError("partitions must be positive")
        if self.neighbors < 2:
            raise ValueError("neighbors must be at least 2")
        if self.generations < 1:
            raise ValueError("generations must be positive")
        if not isinstance(self.evaluation_budgets, (list, tuple)):
            raise ValueError("evaluation budgets must be a sequence")
        budgets = tuple(self.evaluation_budgets)
        if any(type(value) is not int or value < 1 for value in budgets):
            raise ValueError("evaluation budgets must be positive integers")
        if tuple(sorted(set(budgets))) != budgets:
            raise ValueError("evaluation budgets must be sorted and unique")
        object.__setattr__(self, "evaluation_budgets", budgets)


class MoeadAdapter:
    """Run MOEA/D for a pymoo-compatible problem and injected operators."""

    def __init__(
        self, crossover: Crossover, mutation: Mutation, sampling: Sampling | None = None
    ):
        self.crossover = crossover
        self.mutation = mutation
        self.sampling = (
            sampling if sampling is not None else PermutationRandomSampling()
        )

    def run(self, problem: Any, config: MoeadConfig, seed: int) -> MoeaResult:
        validate_seed(seed)
        setup_started = perf_counter_ns()
        directions = get_reference_directions(
            "das-dennis", problem.n_obj, n_partitions=config.partitions
        )
        if config.neighbors > len(directions):
            raise ValueError(
                "neighbors cannot exceed the number of reference directions "
                f"({len(directions)})"
            )
        algorithm = MOEAD(
            ref_dirs=directions,
            n_neighbors=config.neighbors,
            sampling=self.sampling,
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
        result = minimize(
            problem, algorithm, ("n_gen", config.generations), **run_options
        )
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
            initial_population=recorder.solutions,
            initial_objectives=recorder.objectives,
            adapter_setup_ns=adapter_setup_ns,
            pymoo_run_ns=pymoo_run_ns,
            checkpoints=(
                () if checkpoint_recorder is None else checkpoint_recorder.results()
            ),
        )
