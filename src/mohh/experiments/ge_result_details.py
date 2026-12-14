"""Validate persisted candidate mappings and per-instance ranking details."""

import math
from typing import Any


def matches_population(
    state: Any, result: dict[str, Any], require_mapping: bool
) -> bool:
    population = result.get("population")
    return (
        isinstance(population, list)
        and len(population) == len(state.population)
        and all(
            _same_individual(saved, current, require_mapping)
            for saved, current in zip(state.population, population, strict=True)
        )
    )


def matches_instance_results(result: dict[str, Any], ranking: Any) -> bool:
    context = ranking.evaluation_context
    actual = result.get("instance_results")
    if context is None or not isinstance(actual, dict):
        return False
    if set(actual) != set(context.instance_ids):
        return False
    return all(
        _matches_instance(actual[instance], instance, context, ranking)
        for instance in context.instance_ids
    )


def _matches_instance(record: Any, instance: str, context: Any, ranking: Any) -> bool:
    if not isinstance(record, dict):
        return False
    legacy = set(record) == {"archive_id", "seed", "nadir", "hypervolumes", "ranks"}
    current = set(record) == {
        "archive_id",
        "seed",
        "nadir",
        "indicator",
        "indicator_values",
        "ranks",
    }
    if not legacy and not current:
        return False
    if legacy and ranking.indicator != "hypervolume":
        return False
    values_key = "hypervolumes" if legacy else "indicator_values"
    expected_values = ranking.instance_indicator_values[instance]
    return (
        record["archive_id"] == ranking.instance_archive_ids[instance]
        and type(record["seed"]) is int
        and record["seed"] == context.seed_for_instance(instance)
        and (legacy or record["indicator"] == ranking.indicator)
        and _matches_numeric_list(record["nadir"], ranking.instance_nadirs[instance])
        and _matches_metrics(
            record[values_key],
            expected_values,
        )
        and _matches_metrics(record["ranks"], ranking.instance_ranks[instance])
    )


def _matches_numeric_list(actual: Any, expected: Any) -> bool:
    return (
        isinstance(actual, list)
        and all(_finite_number(value) for value in actual)
        and actual == expected.tolist()
    )


def _matches_metrics(actual: Any, expected: Any) -> bool:
    return (
        isinstance(actual, dict)
        and set(actual) == set(expected)
        and all(_finite_number(value) for value in actual.values())
        and actual == dict(expected)
    )


def _same_individual(saved: Any, current: Any, require_mapping: bool) -> bool:
    phenotype = saved.mapping.phenotype
    return (
        isinstance(current, dict)
        and current.get("candidate_id") == saved.candidate_id
        and _integer_genome(current.get("genome"), saved.genome)
        and _finite_number(current.get("fitness"))
        and current["fitness"] == saved.fitness
        and current.get("phenotype")
        == (list(phenotype) if phenotype is not None else None)
        and (
            not require_mapping or _same_mapping(current.get("mapping"), saved.mapping)
        )
    )


def _same_mapping(value: Any, expected: Any) -> bool:
    fields = {
        "used_codons": expected.used_codons,
        "codon_cursor": expected.codon_cursor,
        "unique_codon_positions_used": list(expected.unique_codon_positions_used),
        "expansions": expected.expansions,
        "nodes": expected.nodes,
        "wraps": expected.wraps,
        "depth": expected.depth,
        "invalid": expected.invalid,
        "failure_reason": expected.failure_reason,
    }
    if not isinstance(value, dict) or set(value) != set(fields):
        return False
    integer_fields = set(fields) - {
        "unique_codon_positions_used",
        "invalid",
        "failure_reason",
    }
    return (
        all(type(value[key]) is int and value[key] >= 0 for key in integer_fields)
        and isinstance(value["unique_codon_positions_used"], list)
        and all(
            type(item) is int and item >= 0
            for item in value["unique_codon_positions_used"]
        )
        and type(value["invalid"]) is bool
        and (
            value["failure_reason"] is None or isinstance(value["failure_reason"], str)
        )
        and value == fields
    )


def _integer_genome(value: Any, expected: tuple[int, ...]) -> bool:
    return (
        isinstance(value, list)
        and all(type(codon) is int for codon in value)
        and value == list(expected)
    )


def _finite_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)
