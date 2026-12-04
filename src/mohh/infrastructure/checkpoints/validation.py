"""Validation and reconstruction of checkpoint state."""

from typing import Any

import numpy as np

from mohh.search.ge.models import GESearchConfig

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
    if not isinstance(value, dict) or set(value) != _STATE_FIELDS:
        raise ValueError("checkpoint state has an invalid structure")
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
    tasks = (value["completed_tasks"], value["pending_tasks"])
    events = value["variation_events"]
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
    return CheckpointState(
        generation,
        tuple(read_individual(item, codon_values=codon_values) for item in population),
        value["rng_state"],
        evaluations,
        tuple(tasks[0]),
        tuple(tasks[1]),
        parsed_events,
        seed,
        codon_values,
        search_config,
        grammar_fingerprint,
    )


def _read_search_config(value: Any) -> GESearchConfig | None:
    if value is None:
        return None
    fields = {
        "population_size",
        "genome_length",
        "generations",
        "tournament_size",
        "mutation_probability",
        "codon_values",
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
