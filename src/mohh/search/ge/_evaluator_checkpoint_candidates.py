"""Private decision-result codecs for GE evaluator checkpoints."""

from collections.abc import Mapping
from typing import cast

import numpy as np
from numpy.typing import NDArray

from mohh.evaluation import EvaluationContext
from mohh.evaluation.contracts import CandidateInstanceResult
from mohh.ranking import ArchiveState


def _encode_instance_results(
    values: Mapping[str, Mapping[str, CandidateInstanceResult]],
) -> dict[str, object]:
    return {
        candidate: {
            instance: {
                "solutions": result.solutions.tolist(),
                "solutions_dtype": result.solutions.dtype.str,
                "solutions_shape": list(result.solutions.shape),
                "weak_non_dominated": result.weak_non_dominated,
                "unique_solutions": result.unique_solutions,
                "strong_non_dominated": result.strong_non_dominated,
            }
            for instance, result in instances.items()
        }
        for candidate, instances in values.items()
    }


def _restore_instance_results(
    raw: Mapping[object, object], context: EvaluationContext
) -> dict[str, dict[str, CandidateInstanceResult]]:
    restored = {}
    for candidate, raw_instances in raw.items():
        if not isinstance(candidate, str) or not isinstance(raw_instances, Mapping):
            raise ValueError("historical evaluator candidate results are invalid")
        if set(raw_instances) != set(context.instance_ids):
            raise ValueError("historical evaluator candidate instances are invalid")
        instances = {}
        for instance, value in raw_instances.items():
            if not isinstance(instance, str) or not isinstance(value, Mapping):
                raise ValueError("historical evaluator instance result is invalid")
            instances[instance] = _restore_one_instance_result(value)
        restored[candidate] = instances
    return restored


def _restore_one_instance_result(
    value: Mapping[object, object],
) -> CandidateInstanceResult:
    fields = {
        "solutions",
        "solutions_dtype",
        "solutions_shape",
        "weak_non_dominated",
        "unique_solutions",
        "strong_non_dominated",
    }
    if set(value) != fields:
        raise ValueError("historical evaluator instance result is incomplete")
    solutions = _restore_solutions(value)
    counts = tuple(
        value[name]
        for name in (
            "weak_non_dominated",
            "unique_solutions",
            "strong_non_dominated",
        )
    )
    if any(type(count) is not int for count in counts):
        raise ValueError("historical evaluator solution counts are invalid")
    return CandidateInstanceResult(
        solutions,
        cast(int, counts[0]),
        cast(int, counts[1]),
        cast(int, counts[2]),
    )


def _restore_solutions(value: Mapping[object, object]) -> NDArray[np.generic]:
    dtype = value["solutions_dtype"]
    shape = value["solutions_shape"]
    if not isinstance(dtype, str) or not isinstance(shape, (list, tuple)):
        raise ValueError("historical evaluator solution metadata is invalid")
    try:
        parsed_dtype = np.dtype(dtype)
    except TypeError as error:
        raise ValueError("historical evaluator solution dtype is invalid") from error
    if (
        parsed_dtype.kind not in {"i", "u", "f"}
        or len(shape) != 2
        or any(type(dimension) is not int or dimension < 1 for dimension in shape)
    ):
        raise ValueError("historical evaluator solution metadata is invalid")
    solutions = np.asarray(value["solutions"], dtype=parsed_dtype)
    if solutions.shape != tuple(shape):
        raise ValueError("historical evaluator solution shape is invalid")
    return solutions


def _validate_instance_results(
    results: dict[str, dict[str, CandidateInstanceResult]],
    genomes: Mapping[str, tuple[int, ...]],
    archives: Mapping[str, ArchiveState],
    legacy_verification: bool,
) -> None:
    if legacy_verification:
        if results:
            raise ValueError(
                "legacy verification state has unexpected candidate results"
            )
        return
    if set(results) != set(genomes):
        raise ValueError(
            "historical evaluator instance results and candidates disagree"
        )
    for candidate, by_instance in results.items():
        for instance, value in by_instance.items():
            front = archives[instance].fronts[candidate]
            if value.strong_non_dominated != len(np.unique(front, axis=0)):
                raise ValueError(
                    "historical evaluator strong counts disagree with fronts"
                )
