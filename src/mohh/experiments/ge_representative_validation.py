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
    if not isinstance(value, dict):
        return False
    search = config.get("search")
    population = result.get("population")
    if not isinstance(search, dict) or not isinstance(population, list):
        return False
    if value.get("selection") == "historical_finalists":
        historical_population = result.get("historical_population")
        historical_ids = [
            item.get("candidate_id")
            for item in historical_population or ()
            if isinstance(item, dict)
        ]
        if (
            value.get("elite_size") != 0
            or not isinstance(historical_population, list)
            or len(historical_ids) != len(historical_population)
            or any(not isinstance(candidate, str) for candidate in historical_ids)
            or len(set(historical_ids)) != len(historical_ids)
        ):
            return False
        candidate_ids = set(historical_ids)
        return (
            set(value) == {"elite_size", "selection", "best", "middle", "worst"}
            and all(
                isinstance(value.get(name), str)
                and value[name] in candidate_ids
                for name in ("best", "middle", "worst")
            )
        )
    try:
        search_config = GESearchConfig(**search)
        elite_size = search_config.effective_elite_size()
        representative_size = search_config.effective_representative_size()
        indices = elite_representative_indices(len(population), representative_size)
    except (TypeError, ValueError):
        return False
    expected = {
        "elite_size": elite_size,
        "selection": "process_elite",
        "best": population[indices[0]].get("candidate_id"),
        "middle": population[indices[1]].get("candidate_id"),
        "worst": population[indices[2]].get("candidate_id"),
    }
    if not isinstance(value, dict):
        return False
    if "selection" not in value:
        expected.pop("selection")
    return value == expected
