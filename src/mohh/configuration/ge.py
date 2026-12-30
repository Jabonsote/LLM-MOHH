"""Validated JSON configuration for executable GE experiments."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from mohh.configuration.models import ComponentConfig
from mohh.configuration.moea_strategy import MoeaStrategyConfig
from mohh.configuration.search_moea_profile import (
    is_smoke_profile,
    normalize_search_moea,
    validate_search_moea,
)
from mohh.core.identity import config_id
from mohh.data.dataset_sampling import DatasetSelection, select_instances
from mohh.moea.profile import FINAL_EXPERIMENT_SEEDS, moead_profile_payload
from mohh.search.ge import GESearchConfig

if TYPE_CHECKING:
    from mohh.moea.registry import MoeaRegistry


@dataclass(frozen=True)
class GEInstanceConfig:
    instance_id: str
    problem: ComponentConfig


@dataclass(frozen=True)
class GEExperimentConfig:
    grammar: str
    search: GESearchConfig
    instances: tuple[GEInstanceConfig, ...]
    moea: ComponentConfig
    context_id: str
    moea_strategy: MoeaStrategyConfig | None = None
    seed: int = 42
    dataset_selection: DatasetSelection = DatasetSelection()
    # Explicitly persisted so dataclasses.replace() cannot lose the smoke
    # marker during cluster seed overrides or resume.
    profile: str = "production"

    def __post_init__(self) -> None:
        if not isinstance(self.dataset_selection, DatasetSelection):
            raise ValueError("dataset selection must be a DatasetSelection")
        if not isinstance(self.instances, tuple) or not self.instances:
            raise ValueError("instances must be a nonempty tuple")
        if self.profile not in {"production", "smoke"}:
            raise ValueError("GE profile must be production or smoke")
        if self.moea_strategy is not None and not isinstance(
            self.moea_strategy, MoeaStrategyConfig
        ):
            raise ValueError("MOEA strategy must be a MoeaStrategyConfig")

    @property
    def selected_instances(self) -> tuple[GEInstanceConfig, ...]:
        """Instances after applying the declared dataset selection policy."""
        return select_instances(self.instances, self.dataset_selection)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "GEExperimentConfig":
        from mohh.configuration.ge_validation import parse_configuration

        grammar, search, instances, moea, context_id, seed, selection = (
            parse_configuration(value)
        )
        strategy_value = value.get("moea_strategy")
        strategy = (
            None
            if strategy_value is None
            else MoeaStrategyConfig.from_mapping(strategy_value)
        )
        morales = "morales-operator-distributions-v1"
        if search.variation_profile != morales and not is_smoke_profile(value):
            raise ValueError(
                "GE searches must use the Morales variation profile "
                "(two-point crossover, uniform integer mutation); "
                "see mohh.search.ge.morales_variation"
            )
        if not is_smoke_profile(value):
            validate_search_moea(moea)
            moea = normalize_search_moea(moea)
            if strategy is not None:
                # Strategy components have the same fixed scientific budget as
                # the default search MOEA; validation is performed by the model.
                strategy = MoeaStrategyConfig(
                    strategy.name,
                    tuple(normalize_search_moea(item) for item in strategy.cycle),
                )
        profile = value.get("profile", "production")
        config = cls(
            grammar,
            search,
            tuple(GEInstanceConfig(*instance) for instance in instances),
            moea,
            context_id,
            strategy,
            seed,
            selection,
            profile,
        )
        return config

    @classmethod
    def from_resolved(cls, value: Mapping[str, Any]) -> "GEExperimentConfig":
        """Parse a persisted effective configuration with its schema enforced."""
        if value.get("schema_version") != "ge-experiment-config-1":
            raise ValueError("unsupported resolved GE configuration schema")
        instances = value.get("instances")
        if not isinstance(instances, list):
            raise ValueError("resolved GE instances must be a list")
        return cls.from_mapping(
            {
                "grammar": "grammar.bnf",
                "search": value.get("search"),
                "instances": [
                    {"id": item.get("instance_id"), "problem": item.get("problem")}
                    if isinstance(item, Mapping)
                    else item
                    for item in instances
                ],
                "moea": value.get("moea"),
                "moea_strategy": value.get("moea_strategy"),
                "evaluation": value.get("evaluation"),
                "seed": value.get("seed"),
                "profile": value.get("profile", "production"),
            }
        )

    def resolved(
        self, grammar_sha256: str, registry: "MoeaRegistry | None" = None
    ) -> dict[str, Any]:
        from mohh.configuration.ge_validation import _component_dict

        selected_registry = registry
        if selected_registry is None:
            from mohh.moea.composition import default_moea_registry

            selected_registry = default_moea_registry()
        effective = selected_registry.resolve_config(
            self.moea.name, self.moea.parameters or {}
        )
        effective_parameters = asdict(effective)
        if "evaluation_budgets" in effective_parameters:
            effective_parameters["evaluation_budgets"] = list(
                effective_parameters["evaluation_budgets"]
            )
        resolved = {
            "schema_version": "ge-experiment-config-1",
            "grammar_sha256": grammar_sha256,
            "search": asdict(self.search),
            "instances": [
                {
                    "instance_id": item.instance_id,
                    "problem": _component_dict(item.problem),
                }
                for item in self.instances
            ],
            "dataset_selection": self.dataset_selection.to_mapping(),
            "moea": {"name": self.moea.name, "parameters": effective_parameters},
            "evaluation": {"context_id": self.context_id},
            "seed": self.seed,
            **({"profile": "smoke"} if self.profile == "smoke" else {}),
        }
        if self.moea_strategy is not None:
            resolved["moea_strategy"] = self.moea_strategy.to_mapping()
        if self.moea.name == "moead":
            resolved["moead_profile"] = moead_profile_payload()
            resolved["canonical_final_experiment_seeds"] = list(FINAL_EXPERIMENT_SEEDS)
        return resolved

    def experiment_id(
        self,
        grammar_sha256: str,
        provenance: Mapping[str, Any],
        registry: "MoeaRegistry | None" = None,
    ) -> str:
        return config_id(
            {
                "configuration": self.resolved(grammar_sha256, registry),
                "provenance": dict(provenance),
            }
        )
