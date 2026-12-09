"""Small pymoo mutation adapters."""

import numpy as np
from pymoo.core.mutation import Mutation  # type: ignore[import-untyped]


class NoMutation(Mutation):  # type: ignore[misc]
    """Explicit null object for experiments without mutation."""

    def _do(self, problem, values, **kwargs):  # type: ignore[no-untyped-def]
        return values


class SwapMutation(Mutation):  # type: ignore[misc]
    """Swap two positions in each selected permutation using pymoo's RNG."""

    def __init__(self, probability: float = 1.0) -> None:
        if isinstance(probability, bool) or not isinstance(probability, (int, float)):
            raise ValueError("mutation probability must be between 0 and 1")
        if not np.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("mutation probability must be between 0 and 1")
        super().__init__(prob=float(probability))

    def _do(self, problem, values, random_state=None, **kwargs):  # type: ignore[no-untyped-def]
        if random_state is None:
            raise ValueError("swap mutation requires pymoo's random generator")
        result = np.array(values, copy=True)
        if result.shape[-1] < 2:
            return result
        for row in result:
            left, right = random_state.choice(result.shape[-1], 2, replace=False)
            row[left], row[right] = row[right], row[left]
        return result


def profile_mutation(enabled: object, probability: object) -> Mutation:
    """Build the default disabled mutation profile unless explicitly enabled."""
    if type(enabled) is not bool:
        raise ValueError("mutation_enabled must be a boolean")
    probability_value = _validated_probability(probability, "mutation_probability")
    if enabled:
        return SwapMutation(probability_value)
    if probability_value != 0:
        raise ValueError("disabled mutation probability must be 0")
    return NoMutation()


def _validated_probability(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be between 0 and 1")
    probability = float(value)
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError(f"{label} must be between 0 and 1")
    return probability
