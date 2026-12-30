"""Configured MOEA runner shared by search and cohort evaluation use cases."""

from collections.abc import Mapping
from typing import Any

from pymoo.core.sampling import Sampling  # type: ignore[import-untyped]

from mohh.configuration.models import ComponentConfig
from mohh.evaluation.initial_population_plan import InitialPopulationPlan
from mohh.experiments.initial_population_binding import (
    sampling_for_instance,
    validate_plan_context,
    validate_plan_instances,
)
from mohh.experiments.moea_execution import BoundMoeaRunner, execute_moea
from mohh.moea.composition import default_moea_registry
from mohh.moea.contracts import MoeaResult
from mohh.moea.registry import MoeaRegistry
from mohh.operators.permutation import PairOperator
from mohh.problems.contracts import Problem


class ConfiguredMoeaRunner:
    """Build MOEA adapters and optionally bind a shared initial cohort plan."""

    def __init__(
        self,
        config: ComponentConfig,
        registry: MoeaRegistry,
        *,
        sampling: Sampling | None = None,
        population_plan: InitialPopulationPlan | None = None,
        search_split: str | None = None,
        experiment_seed: int | None = None,
        repetition: int | None = None,
    ) -> None:
        if sampling is not None and population_plan is not None:
            raise ValueError("sampling and population_plan are mutually exclusive")
        if population_plan is not None:
            validate_plan_context(
                population_plan,
                search_split=search_split,
                experiment_seed=experiment_seed,
                repetition=repetition,
            )
        self._config = config
        self._registry = registry
        self._sampling = sampling
        self._population_plan = population_plan
        self._search_split = search_split
        self._validated_instance_signature: tuple[tuple[str, int], ...] | None = None
        self._bound_runners: dict[tuple[str, int], BoundMoeaRunner] = {}

    @property
    def population_plan_id(self) -> str | None:
        """Identity of the initial cohort plan consumed by this runner."""
        return None if self._population_plan is None else self._population_plan.plan_id

    @property
    def population_plan(self) -> InitialPopulationPlan | None:
        """Expose the immutable plan for evaluator-side result verification."""
        return self._population_plan

    @property
    def search_split(self) -> str | None:
        """Dataset split bound to the optional population plan."""
        return self._search_split

    @property
    def config(self) -> ComponentConfig:
        return self._config

    def for_instance(self, instance_id: str, problem: Problem) -> Any:
        """Bind the correct fixed sampler when called from shared evaluation."""
        if self._population_plan is None:
            return self
        key = (instance_id, id(problem))
        cached = self._bound_runners.get(key)
        if cached is not None:
            return cached
        cohort = self._population_plan.cohorts.get(instance_id)
        if cohort is None:
            raise ValueError(f"population plan lacks instance {instance_id!r}")
        bound = BoundMoeaRunner(
            self._config,
            self._registry,
            sampling_for_instance(
                self._population_plan,
                instance_id,
                problem,
                self._config,
                self._registry,
            ),
            cohort.decisions,
        )
        self._bound_runners[key] = bound
        return bound

    def validate_instances(self, instances: Mapping[str, Problem]) -> None:
        """Preflight every planned problem before the first MOEA execution."""
        if self._population_plan is not None:
            signature = tuple(
                sorted(
                    (str(instance_id), id(problem))
                    for instance_id, problem in instances.items()
                )
            )
            if signature == self._validated_instance_signature:
                return
            validate_plan_instances(
                self._population_plan,
                instances,
                self._config,
                self._registry,
            )
            self._validated_instance_signature = signature

    def __call__(
        self,
        operator: PairOperator,
        problem: Problem,
        seed: int,
        initial_population=None,
    ) -> MoeaResult:
        if self._population_plan is not None:
            raise ValueError("planned MOEA runner must be selected for an instance")
        return execute_moea(
            self._config,
            self._registry,
            self._sampling,
            operator,
            problem,
            seed,
            initial_population,
        )


def build_configured_moea_runner(
    config: ComponentConfig,
    *,
    registry: MoeaRegistry | None = None,
    sampling: Sampling | None = None,
    population_plan: InitialPopulationPlan | None = None,
    search_split: str | None = None,
    experiment_seed: int | None = None,
    repetition: int | None = None,
) -> ConfiguredMoeaRunner:
    """Create the runner used by both GE and LLaMEA evaluation adapters."""
    return ConfiguredMoeaRunner(
        config,
        registry or default_moea_registry(),
        sampling=sampling,
        population_plan=population_plan,
        search_split=search_split,
        experiment_seed=experiment_seed,
        repetition=repetition,
    )
