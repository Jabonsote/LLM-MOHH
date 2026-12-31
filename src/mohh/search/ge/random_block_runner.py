"""Per-operator random MOEA block execution for the optional GE strategy."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np

from mohh.configuration.models import ComponentConfig
from mohh.configuration.moea_strategy import MoeaStrategyConfig
from mohh.moea.contracts import MoeaResult
from mohh.moea.registry import MoeaRegistry
from mohh.operators.permutation import PairOperator
from mohh.problems.contracts import Problem

if TYPE_CHECKING:
    from mohh.evaluation.initial_population_plan import InitialPopulationPlan


class RandomBlockMoeaRunner:
    """Run each candidate through a seeded random permutation of MOEA blocks."""

    def __init__(
        self,
        strategy: MoeaStrategyConfig,
        *,
        registry: MoeaRegistry,
        population_plan: InitialPopulationPlan | None = None,
        search_split: str | None = None,
        experiment_seed: int | None = None,
        repetition: int | None = None,
    ) -> None:
        self._strategy = strategy
        self._registry = registry
        self._population_plan = population_plan
        self._search_split = search_split
        self._experiment_seed = experiment_seed
        self._repetition = repetition
        self._orders: dict[str, tuple[str, ...]] = {}
        self._initial_populations: dict[str, np.ndarray[Any, Any]] = {}
        self._components = tuple(strategy.cycle)
        block_configs = []
        for component in self._components:
            parameters = {
                **dict(component.parameters or {}),
                "generations": strategy.block_generations,
            }
            if component.name != "moead":
                parameters["eliminate_duplicates"] = False
            block_configs.append(ComponentConfig(component.name, parameters))
        self._block_configs = tuple(block_configs)

    @property
    def population_plan_id(self) -> str | None:
        return None if self._population_plan is None else self._population_plan.plan_id

    @property
    def orders(self) -> Mapping[str, tuple[str, ...]]:
        return dict(self._orders)

    def for_instance(self, instance_id: str, problem: Problem) -> "_BoundRandomBlocks":
        return _BoundRandomBlocks(self, instance_id, problem)

    def run_candidate(
        self,
        operator: PairOperator,
        problem: Problem,
        seed: int,
        candidate_id: str,
        instance_id: str,
    ) -> MoeaResult:
        from mohh.experiments.moea_runner import build_configured_moea_runner

        order = self._order(candidate_id, seed)
        self._orders[f"{candidate_id}:{instance_id}"] = order
        current = None
        initial = self._initial_populations.get(instance_id)
        if initial is None and self._population_plan is None:
            initial = self._make_initial_population(instance_id, problem, seed)
            self._initial_populations[instance_id] = initial
        results: list[MoeaResult] = []
        for block, name in enumerate(order):
            component = self._block_configs[
                next(
                    index
                    for index, item in enumerate(self._components)
                    if item.name == name
                )
            ]
            runner = build_configured_moea_runner(
                component,
                registry=self._registry,
                population_plan=self._population_plan if current is None else None,
                search_split=self._search_split if current is None else None,
                experiment_seed=self._experiment_seed if current is None else None,
                repetition=self._repetition if current is None else None,
            )
            selected = runner.for_instance(instance_id, problem)
            result = selected(
                operator, problem, seed, current if current is not None else initial
            )
            results.append(result)
            if block == 0 and initial is None:
                if result.initial_population is None:
                    raise RuntimeError(
                        "MOEA block did not publish its initial population"
                    )
                initial = np.array(result.initial_population, copy=True)
                self._initial_populations[instance_id] = initial
            current = result.final_population
            if current is None:
                raise RuntimeError("MOEA block did not publish its final population")
            current = _population_size(current, component)
        final = results[-1]
        return replace(
            final,
            evaluations=sum(item.evaluations for item in results),
            generations=sum(item.completed_generations for item in results),
            requested_generations=sum(item.completed_generations for item in results),
            completed_generations=sum(item.completed_generations for item in results),
            initial_population=results[0].initial_population,
            initial_objectives=results[0].initial_objectives,
            checkpoints=tuple(
                checkpoint for item in results for checkpoint in item.checkpoints
            ),
        )

    def _order(self, candidate_id: str, seed: int) -> tuple[str, ...]:
        # Keep one reproducible MOEA order per candidate for the whole search.
        order_seed = (
            self._experiment_seed if self._experiment_seed is not None else seed
        )
        digest = hashlib.sha256(f"{candidate_id}|{order_seed}".encode("utf-8")).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
        indexes = rng.permutation(len(self._components))
        return tuple(self._components[int(index)].name for index in indexes)

    def _make_initial_population(
        self, instance_id: str, problem: Problem, seed: int
    ) -> np.ndarray[Any, Any]:
        digest = hashlib.sha256(
            f"initial|{instance_id}|{seed}".encode("utf-8")
        ).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
        return np.asarray(
            [rng.permutation(problem.n_var) for _ in range(105)], dtype=np.int64
        )


def _population_size(
    population: np.ndarray[Any, Any], component: ComponentConfig
) -> np.ndarray[Any, Any]:
    target = int((component.parameters or {}).get("population_size", 105))
    if len(population) == target:
        return population
    if len(population) > target:
        return np.array(population[:target], copy=True)
    indexes = np.arange(target) % len(population)
    return np.array(population[indexes], copy=True)


class _BoundRandomBlocks:
    def __init__(
        self, root: RandomBlockMoeaRunner, instance_id: str, problem: Problem
    ) -> None:
        self._root = root
        self._instance_id = instance_id
        self._problem = problem

    def run_candidate(
        self,
        operator: PairOperator,
        problem: Problem,
        seed: int,
        candidate_id: str,
    ) -> MoeaResult:
        if problem is not self._problem:
            raise ValueError("random MOEA block runner received a different problem")
        return self._root.run_candidate(
            operator, problem, seed, candidate_id, self._instance_id
        )
