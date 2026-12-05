"""Cross-check final GE result summaries against checkpoint scientific state."""

import math
from collections.abc import Mapping
from typing import Any

from mohh.evaluation import EvaluationContext
from mohh.experiments.ge_representative_validation import representatives_match
from mohh.experiments.ge_result_details import (
    matches_instance_results,
    matches_population,
)
from mohh.identity import config_id
from mohh.search.ge.evaluator_checkpoint import decode_state
from mohh.search.ge.models import GESearchConfig


def validate_result_summary(
    state: Any,
    checkpoint: dict[str, Any],
    result: Any,
    config: dict[str, Any],
    *,
    require_representatives: bool = False,
    require_extended_results: bool = False,
    allow_legacy_verification: bool = False,
) -> bool:
    ranking = _ranking_from_state(
        state.evaluation_state, config, allow_legacy_verification
    )
    return ranking is not None and _matches(
        state,
        checkpoint,
        result,
        config,
        ranking,
        require_representatives,
        require_extended_results,
    )


def _ranking_from_state(
    state: Any, config: dict[str, Any], allow_legacy_verification: bool
) -> Any:
    if state is None:
        return None
    moea = config["moea"]
    instances = tuple(item["instance_id"] for item in config["instances"])
    context = EvaluationContext(
        config["evaluation"]["context_id"],
        instances,
        moea["name"],
        config["seed"],
        config_id({"moea": moea["name"], "parameters": moea["parameters"]}),
    )
    *_, ranking = decode_state(
        state, context, allow_legacy_verification=allow_legacy_verification
    )
    return ranking


def _matches(
    state: Any,
    checkpoint: dict[str, Any],
    result: Any,
    config: dict[str, Any],
    ranking: Any,
    require_representatives: bool,
    require_extended_results: bool,
) -> bool:
    if not _matches_budget(state, checkpoint, result, config):
        return False
    return (
        _matches_population_plan(state, result)
        and _matches_ranking(result, ranking)
        and matches_population(state, result, require_extended_results)
        and (not require_extended_results or matches_instance_results(result, ranking))
        and representatives_match(result, config, require_representatives)
    )


def _matches_population_plan(state: Any, result: Any) -> bool:
    """Keep the published plan identity aligned with its checkpoint state."""
    if not isinstance(result, dict):
        return False
    if "initial_population_plan_id" not in result:
        return True
    evaluation = state.evaluation_state
    return isinstance(evaluation, Mapping) and (
        result["initial_population_plan_id"] == evaluation.get("population_plan_id")
    )


def _matches_budget(
    state: Any, checkpoint: dict[str, Any], result: Any, config: dict[str, Any]
) -> bool:
    if (
        not isinstance(result, dict)
        or type(checkpoint.get("generation")) is not int
        or state.generation != checkpoint["generation"]
    ):
        return False
    search = config.get("search")
    if not isinstance(search, dict):
        return False
    expected_config = GESearchConfig(**search)
    return bool(
        state.search_config == expected_config
        and type(result.get("generations")) is int
        and state.generation == search.get("generations")
        and len(state.population) == search.get("population_size")
        and result.get("generations") == state.generation
        and type(result.get("objective_evaluations")) is int
        and result.get("objective_evaluations")
        == state.evaluation_state["evaluation_count"]
    )


def _matches_ranking(result: Any, ranking: Any) -> bool:
    if (
        not isinstance(result, dict)
        or result.get("ranking_snapshot_id") != ranking.snapshot_id
    ):
        return False
    candidates, ranks, fitness = (
        result.get("candidate_ids"),
        result.get("ranks"),
        result.get("fitness"),
    )
    if not isinstance(candidates, list) or len(candidates) != len(set(candidates)):
        return False
    if not isinstance(ranks, dict) or not isinstance(fitness, dict):
        return False
    if set(candidates) != set(ranks) or set(candidates) != set(fitness):
        return False
    if tuple(candidates) != ranking.candidate_ids:
        return False
    if ranks != dict(ranking.ranks) or fitness != dict(ranking.fitness):
        return False
    return all(_finite_number(value) for value in (*ranks.values(), *fitness.values()))


def _finite_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)
