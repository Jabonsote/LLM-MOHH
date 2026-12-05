"""Shared elite representative index rule for GE outputs."""


def elite_representative_indices(
    population_size: int, elite_size: int
) -> tuple[int, int, int]:
    """Return the documented Best/Middle/Worst indices within an elite."""
    if type(population_size) is not int or type(elite_size) is not int:
        raise ValueError("population and elite sizes must be integers")
    if not 1 <= elite_size <= population_size:
        raise ValueError("elite size must fit the result population")
    return 0, (elite_size - 1) // 2, elite_size - 1
