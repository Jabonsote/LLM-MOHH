"""Small validators for file-based GE configuration fields."""

from collections.abc import Mapping
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any

from mohh.configuration.models import ComponentConfig
from mohh.data.dataset_sampling import DatasetSelection
from mohh.search.ge import GESearchConfig


def parse_configuration(
    value: Mapping[str, Any],
) -> tuple[
    str,
    GESearchConfig,
    tuple[tuple[str, ComponentConfig], ...],
    ComponentConfig,
    str,
    int,
    DatasetSelection,
]:
    required = {"grammar", "search", "instances", "moea", "evaluation"}
    allowed = required | {"seed", "dataset", "profile", "moea_strategy"}
    if not isinstance(value, Mapping) or set(value) - allowed:
        raise ValueError("GE configuration fields are invalid")
    if required - set(value):
        raise ValueError("GE configuration is missing required fields")
    try:
        evaluation = _mapping(value["evaluation"], "evaluation")
        if set(evaluation) != {"context_id"}:
            raise ValueError("evaluation must contain only context_id")
        return (
            _grammar_path(value["grammar"]),
            GESearchConfig(**_mapping(value["search"], "search")),
            _instances(value["instances"]),
            _component(value["moea"], "moea"),
            _nonempty(evaluation["context_id"], "context_id"),
            _seed(value.get("seed", 42)),
            _dataset_selection(value.get("dataset")),
        )
    except TypeError as error:
        raise ValueError("GE configuration values are invalid") from error


def _dataset_selection(value: Any) -> DatasetSelection:
    if value is None:
        return DatasetSelection()
    item = _mapping(value, "dataset")
    if set(item) - {"mode", "fraction", "seed"}:
        raise ValueError("dataset selection fields are invalid")
    return DatasetSelection(
        mode=item.get("mode", "all"),
        fraction=item.get("fraction", 1.0),
        seed=item.get("seed", 0),
    )


def _instances(value: Any) -> tuple[tuple[str, ComponentConfig], ...]:
    if not isinstance(value, list) or not value:
        raise ValueError("instances must be a nonempty list")
    entries = tuple(_instance(item) for item in value)
    ids = tuple(item[0] for item in entries)
    if len(set(ids)) != len(ids):
        raise ValueError("instance IDs must be unique")
    return entries


def _instance(value: Any) -> tuple[str, ComponentConfig]:
    item = _mapping(value, "instance")
    if set(item) != {"id", "problem"}:
        raise ValueError("each instance requires only id and problem")
    return _nonempty(item["id"], "instance ID"), _component(item["problem"], "problem")


def _component(value: Any, label: str) -> ComponentConfig:
    item = _mapping(value, label)
    if set(item) - {"name", "parameters"} or "name" not in item:
        raise ValueError(f"{label} component fields are invalid")
    return ComponentConfig(item["name"], item.get("parameters", {}))


def _component_dict(component: ComponentConfig) -> dict[str, Any]:
    return {"name": component.name, "parameters": dict(component.parameters or {})}


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _grammar_path(value: Any) -> str:
    path = PurePosixPath(_nonempty(value, "grammar path"))
    if (
        path.is_absolute()
        or ".." in path.parts
        or "\\" in value
        or PureWindowsPath(value).is_absolute()
        or PureWindowsPath(value).drive
    ):
        raise ValueError("grammar path must stay relative to the configuration")
    return path.as_posix()


def _nonempty(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


def _seed(value: Any) -> int:
    if type(value) is not int or not 0 <= value <= 2**32 - 1:
        raise ValueError("seed must be an integer between 0 and 2**32 - 1")
    return value
