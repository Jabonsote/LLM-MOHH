"""Integrity checks for persisted GE elite representatives."""

from typing import Any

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
    population_size = search.get("population_size")
    offspring_size = search.get("offspring_size")
    if type(population_size) is not int or type(offspring_size) is not int:
        return False
    try:
        indices = elite_representative_indices(
            population_size, population_size - offspring_size
        )
    except ValueError:
        return False
    expected = {
        "elite_size": population_size - offspring_size,
        "best": population[indices[0]].get("candidate_id"),
        "middle": population[indices[1]].get("candidate_id"),
        "worst": population[indices[2]].get("candidate_id"),
    }
    return isinstance(value, dict) and value == expected
