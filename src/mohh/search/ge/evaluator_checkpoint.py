"""JSON-compatible state codec for the historical GE evaluator."""

from collections.abc import Mapping
from typing import cast

import numpy as np
from numpy.typing import NDArray

from mohh.evaluation import EvaluationContext
from mohh.evaluation.contracts import CandidateInstanceResult
from mohh.ranking import ArchiveState, RankingSnapshot, rank_archives

_SCHEMA = "ge-historical-evaluator-6"


def encode_state(
    context: EvaluationContext,
    archives: Mapping[str, ArchiveState],
    genomes: Mapping[str, tuple[int, ...]],
    evaluations_by_candidate: Mapping[str, int],
    evaluation_count: int,
    active_cohort: tuple[str, ...],
    instance_results_by_candidate: Mapping[str, Mapping[str, CandidateInstanceResult]],
) -> Mapping[str, object]:
    """Return a detached state document suitable for checkpoint serialization."""
    return {
        "schema": _SCHEMA,
        "context": {
            "context_id": context.context_id,
            "instance_ids": list(context.instance_ids),
            "moea_id": context.moea_id,
            "seed": context.seed,
            "budget_id": context.budget_id,
        },
        "archives": {key: value.to_payload() for key, value in archives.items()},
        "genomes": {key: list(value) for key, value in genomes.items()},
        "evaluations_by_candidate": dict(evaluations_by_candidate),
        "evaluation_count": evaluation_count,
        "active_cohort": list(active_cohort),
        "candidate_instance_results": {
            candidate: {
                instance: {
                    "solutions": value.solutions.tolist(),
                    "solutions_dtype": value.solutions.dtype.str,
                    "solutions_shape": list(value.solutions.shape),
                    "weak_non_dominated": value.weak_non_dominated,
                    "unique_solutions": value.unique_solutions,
                    "strong_non_dominated": value.strong_non_dominated,
                }
                for instance, value in instances.items()
            }
            for candidate, instances in instance_results_by_candidate.items()
        },
    }


def decode_state(
    state: Mapping[str, object],
    context: EvaluationContext,
    *,
    allow_legacy_verification: bool = False,
) -> tuple[
    dict[str, ArchiveState],
    dict[str, tuple[int, ...]],
    dict[str, int],
    dict[str, dict[str, CandidateInstanceResult]],
    tuple[str, ...],
    RankingSnapshot | None,
]:
    """Validate a state document and reconstruct its ranking snapshot."""
    schema = state.get("schema")
    legacy_verification = (
        allow_legacy_verification and schema == "ge-historical-evaluator-5"
    )
    if schema != _SCHEMA and not legacy_verification:
        raise ValueError("unsupported historical evaluator state")
    if not _matches_context(state.get("context"), context):
        raise ValueError("historical evaluator context does not match")
    raw_archives = state.get("archives")
    raw_genomes = state.get("genomes")
    raw_evaluations = state.get("evaluations_by_candidate")
    count = state.get("evaluation_count")
    raw_cohort = state.get("active_cohort")
    raw_instance_results = state.get("candidate_instance_results", {})
    if (
        not isinstance(raw_archives, Mapping)
        or not isinstance(raw_genomes, Mapping)
        or not isinstance(raw_evaluations, Mapping)
        or not isinstance(raw_instance_results, Mapping)
        or not isinstance(raw_cohort, (list, tuple))
    ):
        raise ValueError("historical evaluator state is incomplete")
    if type(count) is not int or count < 0:
        raise ValueError("historical evaluator evaluation count is invalid")
    archives = _restore_archives(raw_archives, context)
    genomes = _restore_genomes(raw_genomes)
    evaluations = _restore_evaluations(raw_evaluations)
    instance_results = _restore_instance_results(raw_instance_results, context)
    active_cohort = _restore_active_cohort(raw_cohort, genomes)
    cohorts = {frozenset(archive.fronts) for archive in archives.values()}
    if len(cohorts) != 1 or next(iter(cohorts)) != set(genomes):
        raise ValueError("historical evaluator archives and genomes disagree")
    if set(evaluations) != set(genomes) or sum(evaluations.values()) != count:
        raise ValueError("historical evaluator counts and candidates disagree")
    _validate_instance_results(instance_results, genomes, archives, legacy_verification)
    ranking = rank_archives(context, archives, active_cohort) if active_cohort else None
    return archives, genomes, evaluations, instance_results, active_cohort, ranking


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


def resolve_candidate_instance_result(
    state: Mapping[str, object],
    context: EvaluationContext,
    candidate_id: str,
    instance_id: str,
) -> CandidateInstanceResult:
    """Resolve one exact decision set and its counts from persisted GE state."""
    if not isinstance(candidate_id, str) or not candidate_id.strip():
        raise ValueError("candidate identity is required")
    if instance_id not in context.instance_ids:
        raise ValueError("instance identity is outside the evaluator context")
    _, _, _, results, _, _ = decode_state(state, context)
    try:
        return results[candidate_id][instance_id]
    except KeyError as error:
        raise ValueError("candidate-instance result is unavailable") from error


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


def _restore_active_cohort(
    raw: list[object] | tuple[object, ...], genomes: Mapping[str, tuple[int, ...]]
) -> tuple[str, ...]:
    cohort = tuple(candidate for candidate in raw if isinstance(candidate, str))
    if len(cohort) != len(raw):
        raise ValueError("historical evaluator active cohort is invalid")
    if len(set(cohort)) != len(cohort) or not set(cohort).issubset(genomes):
        raise ValueError("historical evaluator active cohort is inconsistent")
    return cohort


def _restore_archives(
    raw: Mapping[object, object], context: EvaluationContext
) -> dict[str, ArchiveState]:
    archives = {
        key: ArchiveState.from_payload(value)
        for key, value in raw.items()
        if isinstance(key, str) and isinstance(value, Mapping)
    }
    if set(archives) != set(context.instance_ids) or len(archives) != len(raw):
        raise ValueError("historical evaluator archives are invalid")
    if any(
        archive.context_id != context.archive_id(instance)
        for instance, archive in archives.items()
    ):
        raise ValueError("historical evaluator archive context does not match")
    return archives


def _restore_genomes(raw: Mapping[object, object]) -> dict[str, tuple[int, ...]]:
    genomes: dict[str, tuple[int, ...]] = {}
    for candidate_id, values in raw.items():
        if not isinstance(candidate_id, str) or not isinstance(values, (list, tuple)):
            raise ValueError("historical evaluator genome entry is invalid")
        if not values or any(type(value) is not int or value < 0 for value in values):
            raise ValueError("historical evaluator genome codons are invalid")
        genomes[candidate_id] = tuple(values)
    return genomes


def _restore_evaluations(raw: Mapping[object, object]) -> dict[str, int]:
    evaluations = {}
    for candidate_id, count in raw.items():
        if not isinstance(candidate_id, str) or type(count) is not int or count < 1:
            raise ValueError("historical evaluator candidate count is invalid")
        evaluations[candidate_id] = count
    return evaluations


def _matches_context(value: object, context: EvaluationContext) -> bool:
    if not isinstance(value, Mapping):
        return False
    instances = value.get("instance_ids")
    return (
        value.get("context_id") == context.context_id
        and isinstance(instances, (list, tuple))
        and tuple(instances) == context.instance_ids
        and value.get("moea_id") == context.moea_id
        and value.get("seed") == context.seed
        and value.get("budget_id") == context.budget_id
    )
