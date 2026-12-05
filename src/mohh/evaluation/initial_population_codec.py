"""JSON codec for immutable initial-population evidence in checkpoints."""

from collections.abc import Mapping
from typing import cast

import numpy as np
from numpy.typing import NDArray

from mohh.evaluation.contracts import (
    EvaluationContext,
    InitialPopulationSnapshot,
)


def encode_initial_populations(
    values: Mapping[str, InitialPopulationSnapshot],
) -> dict[str, object]:
    """Encode snapshots without losing array dtype or shape."""
    return {
        instance: {
            "population": value.population.tolist(),
            "population_dtype": value.population.dtype.str,
            "population_shape": list(value.population.shape),
            "objectives": value.objectives.tolist(),
            "objectives_dtype": value.objectives.dtype.str,
            "objectives_shape": list(value.objectives.shape),
            "content_sha256": value.content_sha256,
        }
        for instance, value in values.items()
    }


def restore_initial_populations(
    raw: Mapping[object, object], context: EvaluationContext
) -> dict[str, InitialPopulationSnapshot]:
    """Restore and validate snapshots belonging to the evaluation context."""
    if not set(raw).issubset(set(context.instance_ids)):
        raise ValueError("initial population snapshot has an unknown instance")
    restored = {}
    for instance, value in raw.items():
        if not isinstance(instance, str) or not isinstance(value, Mapping):
            raise ValueError("initial population snapshot is invalid")
        restored[instance] = _restore_initial_population(value)
    return restored


def _restore_initial_population(
    value: Mapping[object, object],
) -> InitialPopulationSnapshot:
    fields = {
        "population",
        "population_dtype",
        "population_shape",
        "objectives",
        "objectives_dtype",
        "objectives_shape",
        "content_sha256",
    }
    if set(value) != fields:
        raise ValueError("initial population snapshot is incomplete")
    if value["objectives_dtype"] != np.dtype(np.float64).str:
        raise ValueError("initial objectives dtype is invalid")
    population = _restore_array(value, "population")
    objectives = _restore_array(value, "objectives")
    digest = value["content_sha256"]
    if not isinstance(digest, str):
        raise ValueError("initial population content identity is invalid")
    return InitialPopulationSnapshot(
        population, cast(NDArray[np.float64], objectives), digest
    )


def _restore_array(value: Mapping[object, object], name: str) -> NDArray[np.generic]:
    dtype, shape = value[f"{name}_dtype"], value[f"{name}_shape"]
    if not isinstance(dtype, str) or not isinstance(shape, (list, tuple)):
        raise ValueError("initial population array metadata is invalid")
    try:
        parsed_dtype = np.dtype(dtype)
    except TypeError as error:
        raise ValueError("initial population array dtype is invalid") from error
    if parsed_dtype.kind not in {"i", "u", "f"} or len(shape) != 2:
        raise ValueError("initial population array metadata is invalid")
    if any(type(size) is not int or size < 1 for size in shape):
        raise ValueError("initial population array shape is invalid")
    array = np.asarray(value[name], dtype=parsed_dtype)
    if array.shape != tuple(shape):
        raise ValueError("initial population array shape does not match")
    return array
