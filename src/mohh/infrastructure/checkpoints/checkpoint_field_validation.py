"""Field-level validation for checkpoint state documents."""

from typing import Any

import numpy as np

from mohh.search.ge.models import GESearchConfig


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
