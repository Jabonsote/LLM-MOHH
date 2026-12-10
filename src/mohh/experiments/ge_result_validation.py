"""Cross-check final GE result summaries against checkpoint scientific state."""

from typing import Any

from mohh.experiments._ge_result_budget import matches_budget, matches_population_plan
from mohh.experiments._ge_result_context import evaluation_context
from mohh.experiments._ge_result_ranking import matches_ranking
from mohh.experiments.ge_representative_validation import representatives_match
from mohh.experiments.ge_result_details import (
    matches_instance_results,
    matches_population,
)
from mohh.search.ge.evaluator_checkpoint import decode_state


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
    *_, ranking = decode_state(
        state,
        evaluation_context(config),
        allow_legacy_verification=allow_legacy_verification,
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
    if not matches_budget(state, checkpoint, result, config):
        return False
    return (
        matches_population_plan(state, result)
        and matches_ranking(result, ranking)
        and matches_population(state, result, require_extended_results)
        and (not require_extended_results or matches_instance_results(result, ranking))
        and representatives_match(result, config, require_representatives)
    )
