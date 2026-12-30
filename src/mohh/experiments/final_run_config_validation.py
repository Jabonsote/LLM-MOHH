"""Strict parser for the JSON final-evaluation run configuration."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from mohh.experiments.final_run_config_candidates import (
    parse_candidates,
    parse_evaluators,
)
from mohh.experiments.final_run_config_dimensions import (
    parse_budgets,
    parse_repetitions,
)
from mohh.experiments.final_run_config_fields import (
    require_exact_keys,
    require_unique,
    required_string,
    string_list,
)
from mohh.experiments.final_run_config_json import (
    freeze_object,
    reject_secrets,
    require_object,
)
from mohh.experiments.final_run_contracts import FinalRunConfig

_ROOT_KEYS = {
    "dataset_root",
    "manifest_path",
    "dataset_split",
    "instance_ids",
    "candidates",
    "evaluators",
    "repetitions",
    "budgets",
    "sampling_configuration_id",
    "paired_initial_population",
    "provenance",
}
_OPTIONAL_ROOT_KEYS = {"workers"}
_SAMPLERS = {
    "morales-random-keys-seeded-v1",
    "permutation-random-unique-v1",
}


def parse_final_run_config(value: Mapping[str, Any]) -> FinalRunConfig:
    """Parse fields and nested dimensions without reading external files."""
    require_object(value, "configuration")
    reject_secrets(value)
    require_exact_keys(value, _ROOT_KEYS, _OPTIONAL_ROOT_KEYS, "configuration")
    split = required_string(value, "dataset_split", "configuration")
    if split not in {"test", "synthetic"}:
        raise ValueError("dataset_split must be 'test' or 'synthetic'")
    instance_ids = string_list(value["instance_ids"], "instance_ids")
    require_unique(instance_ids, "instance_ids")
    paired = value["paired_initial_population"]
    if type(paired) is not bool:
        raise ValueError("paired_initial_population must be a boolean")
    sampling_id = required_string(value, "sampling_configuration_id", "configuration")
    if sampling_id not in _SAMPLERS:
        raise ValueError(
            f"sampling_configuration_id must be one of {sorted(_SAMPLERS)}"
        )
    workers = value.get("workers", 0)
    if type(workers) is not int or workers < 0:
        raise ValueError("workers must be a non-negative integer")
    evaluators = parse_evaluators(value["evaluators"])
    available_instances = set(instance_ids)
    for index, evaluator in enumerate(evaluators):
        unknown = set(evaluator.excluded_instance_ids) - available_instances
        if unknown:
            raise ValueError(
                f"evaluators[{index}].exclude_instance_ids contains unknown "
                f"instances: {sorted(unknown)}"
            )
    return FinalRunConfig(
        dataset_root=required_string(value, "dataset_root", "configuration"),
        manifest_path=required_string(value, "manifest_path", "configuration"),
        dataset_split=split,
        instance_ids=instance_ids,
        candidates=parse_candidates(value["candidates"]),
        evaluators=evaluators,
        repetitions=parse_repetitions(value["repetitions"]),
        budgets=parse_budgets(value["budgets"]),
        sampling_configuration_id=sampling_id,
        paired_initial_population=paired,
        provenance=freeze_object(value["provenance"], "provenance"),
        workers=workers,
    )
