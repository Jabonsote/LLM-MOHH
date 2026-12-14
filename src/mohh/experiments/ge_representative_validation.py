"""Integrity checks for persisted GE elite representatives."""

from typing import Any

from mohh.search.ge.configuration import GESearchConfig
from mohh.search.ge.representatives import elite_representative_indices


def representatives_match(
    result: dict[str, Any], config: dict[str, Any], required: bool
) -> bool:
    value = result.get("representatives")
    if value is None:
        return not required
    search = config.get("search")
    population = result.get("population")
    if not isinstance(search, dict) or not isinstance(population, list):
        return False
    try:
        search_config = GESearchConfig(**search)
        elite_size = search_config.effective_elite_size()
        representative_size = search_config.effective_representative_size()
        indices = elite_representative_indices(len(population), representative_size)
    except (TypeError, ValueError):
        return False
    expected = {
        "elite_size": elite_size,
        "best": population[indices[0]].get("candidate_id"),
        "middle": population[indices[1]].get("candidate_id"),
        "worst": population[indices[2]].get("candidate_id"),
    }
    return isinstance(value, dict) and value == expected
