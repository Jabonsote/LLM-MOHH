"""Field-level validation for persisted GE run documents."""

from typing import Any


def _valid_checkpoint_record(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and set(value) == {"path", "generation", "sha256"}
        and isinstance(value["path"], str)
        and type(value["generation"]) is int
        and value["generation"] >= 0
        and _is_sha256(value["sha256"])
    )


def _valid_result_record(value: Any, schema: str) -> bool:
    fields = {
        "generations",
        "objective_evaluations",
        "ranking_snapshot_id",
        "candidate_ids",
        "ranks",
        "fitness",
        "population",
    }
    if schema != "ge-run-1":
        fields.add("representatives")
    if schema in {"ge-run-6", "ge-run-7"}:
        fields.add("initial_population_plan_id")
    if schema in {"ge-run-3", "ge-run-4", "ge-run-5"}:
        fields.add("instance_results")
    if schema in {"ge-run-6", "ge-run-7"}:
        fields.add("instance_results")
    if schema == "ge-run-7":
        fields.update({"instance_results", "operator_artifacts"})
    return isinstance(value, dict) and set(value) == fields


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )
