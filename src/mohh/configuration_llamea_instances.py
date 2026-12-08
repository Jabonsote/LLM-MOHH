"""Registered problem instance configuration for LLaMEA experiments."""

from dataclasses import dataclass

from mohh.configuration_llamea_json import mapping as _mapping
from mohh.configuration_llamea_json import require_keys as _require_keys
from mohh.configuration_llamea_json import required_text as _required_text
from mohh.configuration_llamea_parsing import build_component as _build_component
from mohh.configuration_models import ComponentConfig


@dataclass(frozen=True)
class LLaMEAInstanceConfig:
    """Registered problem instance reference in the training split."""

    instance_id: str
    problem: ComponentConfig


def _build_instances(value: object) -> tuple[LLaMEAInstanceConfig, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError("instances must be a nonempty array")
    instances: list[LLaMEAInstanceConfig] = []
    for entry in value:
        item = _mapping(entry, "instance")
        _require_keys(item, {"id", "problem"}, "instance")
        instances.append(
            LLaMEAInstanceConfig(
                _required_text(item["id"], "instance id"),
                _build_component(item["problem"], "problem"),
            )
        )
    return tuple(instances)


def _validate_instances(instances: tuple[LLaMEAInstanceConfig, ...]) -> None:
    if not instances or any(
        not isinstance(item, LLaMEAInstanceConfig) for item in instances
    ):
        raise ValueError("at least one configured training instance is required")
    ids = tuple(item.instance_id for item in instances)
    if any(not isinstance(value, str) or not value.strip() for value in ids) or len(
        set(ids)
    ) != len(ids):
        raise ValueError("training instance identities must be unique and nonempty")
    if any(not isinstance(item.problem, ComponentConfig) for item in instances):
        raise ValueError("training instances require registered problem components")
