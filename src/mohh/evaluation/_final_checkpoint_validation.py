"""Checkpoint budget and generation consistency for final observations."""

from typing import Any


def validate_checkpoint_metadata(item: Any) -> None:
    """Require a matching checkpoint budget, generation and capture counters."""
    requested = item.requested_evaluations
    generation = item.checkpoint_generation
    if (requested is None) != (generation is None):
        raise ValueError("checkpoint budget and generation must be provided together")
    if requested is not None and (
        type(requested) is not int
        or requested < 1
        or type(generation) is not int
        or generation < 1
    ):
        raise ValueError("checkpoint budget and generation must be positive integers")
    if requested is not None and generation is not None:
        expected_generation = max(1, requested // item.population_size)
        if generation != expected_generation:
            raise ValueError(
                f"checkpoint generation {generation} does not match expected "
                f"generation {expected_generation} for budget {item.budget_id!r} "
                f"({requested} requested evaluations, "
                f"population {item.population_size})"
            )
        _validate_capture_counters(item, generation)


def _validate_capture_counters(item: Any, generation: int) -> None:
    # The recorder sees generation 1 just after evaluating the initial cohort.
    if item.completed_generations != generation - 1:
        raise ValueError("checkpoint generation counters are inconsistent")
    actual = item.objective_evaluations
    if actual < item.population_size:
        raise ValueError("checkpoint actual evaluations are below the population size")
    if generation == 1 and actual != item.population_size:
        raise ValueError(
            "initial checkpoint actual evaluations must match its population size"
        )
