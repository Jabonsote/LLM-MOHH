"""Configuration tests for the synthetic prototype only."""

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from mohh.configuration import DemoConfig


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
