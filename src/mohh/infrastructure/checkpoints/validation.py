"""Validation and reconstruction of checkpoint state."""

from typing import Any

import numpy as np

from mohh.search.ge.models import GESearchConfig, GEVariationEvent

from .individuals import read_event, read_individual
from .models import CheckpointIdentity, CheckpointState

_STATE_FIELDS = {
    "generation",
    "evaluations",
    "population",
    "rng_state",
    "completed_tasks",
    "pending_tasks",
    "seed",
    "codon_values",
    "search_config",
    "grammar_fingerprint",
    "evaluation_state",
    "variation_events",
}


def read_identity(value: Any) -> CheckpointIdentity:
    if not isinstance(value, dict) or set(value) != {
        "experiment_id",
        "protocol_version",
    }:
        raise ValueError("checkpoint identity is invalid")
    if not all(isinstance(item, str) and item for item in value.values()):
        raise ValueError("checkpoint identity values are invalid")
    return CheckpointIdentity(value["experiment_id"], value["protocol_version"])


def read_state(value: Any) -> CheckpointState:
    _validate_state_document(value)
    generation, evaluations = _read_counters(value)
    seed, codon_values, config, fingerprint, evaluation_state = _read_metadata(value)
    completed, pending, events = _read_sequences(value, generation)
    population = value["population"]
    if not isinstance(population, list):
        raise ValueError("checkpoint population is invalid")
    return CheckpointState(
        generation,
        tuple(read_individual(item, codon_values=codon_values) for item in population),
        value["rng_state"],
        evaluations,
        completed,
        pending,
        events,
        seed,
        codon_values,
        config,
        fingerprint,
        evaluation_state,
    )


def _validate_state_document(value: Any) -> None:
    if not isinstance(value, dict) or set(value) != _STATE_FIELDS:
        raise ValueError("checkpoint state has an invalid structure")


def _read_counters(value: dict[str, Any]) -> tuple[int, int]:
    generation = value["generation"]
    if (
        not isinstance(generation, int)
        or isinstance(generation, bool)
        or generation < 0
    ):
        raise ValueError("checkpoint generation is invalid")
    evaluations = value["evaluations"]
    if not _nonnegative_int(evaluations):
        raise ValueError("checkpoint evaluations are invalid")
    return generation, evaluations


def _read_metadata(
    value: dict[str, Any],
) -> tuple[
    int | None, int | None, GESearchConfig | None, str | None, dict[str, Any] | None
]:
    seed = value["seed"]
    if seed is not None and (type(seed) is not int or seed < 0):
        raise ValueError("checkpoint seed is invalid")
    codon_values = value["codon_values"]
    if codon_values is not None and (type(codon_values) is not int or codon_values < 1):
        raise ValueError("checkpoint codon values are invalid")
    search_config = _read_search_config(value["search_config"])
    grammar_fingerprint = value["grammar_fingerprint"]
    if grammar_fingerprint is not None and (
        not isinstance(grammar_fingerprint, str)
        or len(grammar_fingerprint) != 64
        or any(char not in "0123456789abcdef" for char in grammar_fingerprint)
    ):
        raise ValueError("checkpoint grammar fingerprint is invalid")
    evaluation_state = value["evaluation_state"]
    if evaluation_state is not None and not isinstance(evaluation_state, dict):
        raise ValueError("checkpoint evaluator state must be an object")
    return seed, codon_values, search_config, grammar_fingerprint, evaluation_state


def _read_sequences(
    value: dict[str, Any], generation: int
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[GEVariationEvent, ...]]:
    tasks = (value["completed_tasks"], value["pending_tasks"])
    events = value["variation_events"]
    if (
        not all(_tasks(items) for items in tasks)
        or not isinstance(value["rng_state"], dict)
        or not isinstance(events, list)
    ):
        raise ValueError("checkpoint state values are invalid")
    _validate_rng_state(value["rng_state"])
    population = value["population"]
    if not isinstance(population, list):
        raise ValueError("checkpoint population is invalid")
    parsed_events = tuple(read_event(item) for item in events)
    if tuple(event.generation for event in parsed_events) != tuple(range(generation)):
        raise ValueError("checkpoint variation history is incomplete or unordered")
    return tuple(tasks[0]), tuple(tasks[1]), parsed_events


def _read_search_config(value: Any) -> GESearchConfig | None:
    if value is None:
        return None
    fields = {
        "population_size",
        "genome_length",
        "generations",
        "tournament_size",
        "offspring_size",
        "crossover_probability",
        "mutation_probability",
        "codon_values",
        "rejection_attempt_factor",
        "reject_duplicate_phenotypes",
        "variation_profile",
    }
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError("checkpoint search configuration is invalid")
    try:
        return GESearchConfig(**value)
    except (TypeError, ValueError) as error:
        raise ValueError("checkpoint search configuration is invalid") from error


def _tasks(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _nonnegative_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _validate_rng_state(state: dict[str, Any]) -> None:
    try:
        np.random.default_rng().bit_generator.state = state
    except (TypeError, ValueError, KeyError) as error:
        raise ValueError("checkpoint RNG state is invalid") from error
