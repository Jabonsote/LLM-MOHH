"""Configuration tests for the synthetic prototype only."""

import json
from pathlib import Path
from types import MappingProxyType

import pytest
from jsonschema import Draft202012Validator

from mohh.configuration import DemoConfig, ExperimentConfig


def test_defaults_are_resolved_consistently():
    assert DemoConfig.from_mapping({}).to_dict() == DemoConfig().to_dict()


@pytest.mark.parametrize(
    "values",
    [
        {"unknown": 1},
        {"operator": "other"},
        {"operator": []},
        {"seed": True},
        {"seed": -1},
        {"generations": 0},
        {"partitions": 1, "neighbors": 3},
    ],
)
def test_invalid_configuration_is_rejected(values):
    with pytest.raises(ValueError):
        DemoConfig.from_mapping(values)


def test_demo_schema_accepts_defaults_and_rejects_unknown_fields():
    schema_path = (
        Path(__file__).resolve().parents[1] / "schemas/demo-config.schema.json"
    )
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    assert validator.is_valid(DemoConfig().to_dict())
    assert not validator.is_valid({"unknown": 1})


def test_experiment_config_resolves_components_and_defaults():
    config = ExperimentConfig.from_mapping(
        {
            "problem": {"name": "mqap", "parameters": {"instance": "small"}},
            "operator": {"name": "pmx"},
            "moea": {"name": "smsemoa", "parameters": {"population_size": 4}},
            "budget": {"unit": "generations", "value": 2},
        }
    )
    assert config.problem.name == "mqap"
    assert config.moea.parameters["population_size"] == 4
    assert config.execution.backend == "local"
    with pytest.raises(TypeError):
        config.moea.parameters["new"] = 1


def test_experiment_config_copies_component_parameters():
    parameters = {"population_size": 4}
    config = ExperimentConfig.from_mapping(
        {
            "problem": {"name": "mqap"},
            "operator": {"name": "cx"},
            "moea": {"name": "nsga2", "parameters": parameters},
        }
    )
    parameters["population_size"] = 99
    assert config.moea.parameters["population_size"] == 4


def test_component_config_accepts_read_only_mappings():
    config = ExperimentConfig.from_mapping(
        {
            "problem": {"name": "mqap"},
            "operator": {"name": "cx"},
            "moea": {
                "name": "nsga2",
                "parameters": MappingProxyType({"population_size": 4}),
            },
        }
    )
    assert config.moea.parameters["population_size"] == 4


def test_component_and_budget_types_fail_with_configuration_errors():
    with pytest.raises(ValueError, match="parameter names"):
        ExperimentConfig.from_mapping(
            {
                "problem": {"name": "mqap", "parameters": {1: "bad"}},
                "operator": {"name": "cx"},
                "moea": {"name": "nsga2"},
            }
        )
    with pytest.raises(ValueError, match="budget unit"):
        ExperimentConfig.from_mapping(
            {
                "problem": {"name": "mqap"},
                "operator": {"name": "cx"},
                "moea": {"name": "nsga2"},
                "budget": {"unit": []},
            }
        )


def test_experiment_config_rejects_missing_and_unknown_fields():
    with pytest.raises(ValueError, match="missing"):
        ExperimentConfig.from_mapping({"problem": {"name": "mqap"}})
    with pytest.raises(ValueError, match="unknown"):
        ExperimentConfig.from_mapping(
            {
                "problem": {"name": "mqap"},
                "operator": {"name": "cx"},
                "moea": {"name": "nsga2"},
                "extra": True,
            }
        )


@pytest.mark.parametrize(
    "values",
    [
        None,
        {"problem": [], "operator": {}, "moea": {}},
        {"problem": {}, "operator": {}, "moea": {}, "budget": []},
        {"problem": {}, "operator": {}, "moea": {}, "execution": []},
    ],
)
def test_experiment_config_rejects_non_mapping_sections(values):
    with pytest.raises(ValueError, match="mapping|configuration"):
        ExperimentConfig.from_mapping(values)


@pytest.mark.parametrize(
    "mapping",
    [
        {
            "problem": {"name": ""},
            "operator": {"name": "cx"},
            "moea": {"name": "nsga2"},
        },
        {
            "problem": {"name": "mqap"},
            "operator": {"name": "cx"},
            "moea": {"name": "nsga2"},
            "budget": {"unit": "bad"},
        },
        {
            "problem": {"name": "mqap"},
            "operator": {"name": "cx"},
            "moea": {"name": "nsga2"},
            "execution": {"workers": -1},
        },
        {
            "problem": {"name": "mqap"},
            "operator": {"name": "cx"},
            "moea": {"name": "nsga2"},
            "seed": True,
        },
        {
            "problem": {"name": "mqap"},
            "operator": {"name": "cx"},
            "moea": {"name": "nsga2"},
            "budget": {"value": True},
        },
        {
            "problem": {"name": "mqap"},
            "operator": {"name": "cx"},
            "moea": {"name": "nsga2"},
            "execution": {"workers": True},
        },
        {
            "problem": {"name": 1},
            "operator": {"name": "cx"},
            "moea": {"name": "nsga2"},
        },
        {
            "problem": {"name": "mqap"},
            "operator": {"name": "cx"},
            "moea": {"name": "nsga2"},
            "execution": {"backend": 1},
        },
        {
            "problem": {"name": " "},
            "operator": {"name": "cx"},
            "moea": {"name": "nsga2"},
        },
        {
            "problem": {"name": "mqap"},
            "operator": {"name": "cx"},
            "moea": {"name": "nsga2"},
            "execution": {"backend": " "},
        },
    ],
)
def test_experiment_config_rejects_invalid_component_values(mapping):
    with pytest.raises(ValueError):
        ExperimentConfig.from_mapping(mapping)
