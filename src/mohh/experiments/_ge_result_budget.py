"""Budget and population-plan agreement checks for GE results."""

from collections.abc import Mapping
from typing import Any

from mohh.search.ge.models import GESearchConfig


def matches_budget(
    state: Any, checkpoint: dict[str, Any], result: Any, config: dict[str, Any]
) -> bool:
    """Require checkpoint generation and run budget fields to agree."""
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
    # Checkpoints contain the survivor population.  The transient evaluation
    # cohort can be larger (parents + offspring), but is never published as
    # the generation population.
    expected_size = expected_config.population_size
    return bool(
        state.search_config == expected_config
        and type(result.get("generations")) is int
        and state.generation == search.get("generations")
        and len(state.population) == expected_size
        and result.get("generations") == state.generation
        and type(result.get("objective_evaluations")) is int
        and result.get("objective_evaluations")
        == state.evaluation_state["evaluation_count"]
    )


def matches_population_plan(state: Any, result: Any) -> bool:
    """Keep the published plan identity aligned with its checkpoint state."""
    if not isinstance(result, dict):
        return False
    if "initial_population_plan_id" not in result:
        return True
    evaluation = state.evaluation_state
    return isinstance(evaluation, Mapping) and (
        result["initial_population_plan_id"] == evaluation.get("population_plan_id")
    )
