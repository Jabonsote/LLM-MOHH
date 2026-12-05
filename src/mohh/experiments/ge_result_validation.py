"""Cross-check final GE result summaries against checkpoint scientific state."""

import math
from typing import Any

from mohh.evaluation import EvaluationContext
from mohh.experiments.ge_representative_validation import representatives_match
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
) -> bool:
    ranking = _ranking_from_state(state.evaluation_state, config)
    return ranking is not None and _matches(
        state, checkpoint, result, config, ranking, require_representatives
    )


def _ranking_from_state(state: Any, config: dict[str, Any]) -> Any:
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
    *_, ranking = decode_state(state, context)
    return ranking


def _matches(
    state: Any,
    checkpoint: dict[str, Any],
    result: Any,
    config: dict[str, Any],
    ranking: Any,
    require_representatives: bool,
) -> bool:
    if not _matches_budget(state, checkpoint, result, config):
        return False
    return (
        _matches_ranking(result, ranking)
        and _matches_population(state, result)
        and representatives_match(result, config, require_representatives)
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


def _matches_population(state: Any, result: dict[str, Any]) -> bool:
    population = result.get("population")
    return (
        isinstance(population, list)
        and len(population) == len(state.population)
        and all(
            _same_individual(saved, current)
            for saved, current in zip(state.population, population, strict=True)
        )
    )


def _same_individual(saved: Any, current: Any) -> bool:
    phenotype = saved.mapping.phenotype
    return (
        isinstance(current, dict)
        and current.get("candidate_id") == saved.candidate_id
        and _integer_genome(current.get("genome"), saved.genome)
        and type(current.get("fitness")) in (int, float)
        and math.isfinite(current["fitness"])
        and current.get("fitness") == saved.fitness
        and current.get("phenotype")
        == (list(phenotype) if phenotype is not None else None)
    )


def _integer_genome(value: Any, expected: tuple[int, ...]) -> bool:
    return (
        isinstance(value, list)
        and all(type(codon) is int for codon in value)
        and value == list(expected)
    )


def _finite_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)
