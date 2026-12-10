"""Riesz-energy reference directions and zero-safe ASF decomposition."""

from math import comb

import numpy as np
from numpy.typing import NDArray
from pymoo.core.decomposition import Decomposition  # type: ignore[import-untyped]
from pymoo.util.ref_dirs import (  # type: ignore[import-untyped]
    RieszEnergyReferenceDirectionFactory,
)

from mohh.moea.profile import (
    MOEAD_ENERGY_SEED,
    MOEAD_POPULATION_SIZE,
    MOEAD_WEIGHT_EPSILON,
)

DirectionCache: dict[tuple[int, int, int], NDArray[np.float64]] = {}


class SafeASFDecomposition(Decomposition):  # type: ignore[misc]
    """Decompose as max_i |f_i - ideal_i| / w_i with clipped zero weights."""

    def _do(self, F, weights, **kwargs):  # type: ignore[no-untyped-def]
        safe_weights = np.maximum(
            np.asarray(weights, dtype=np.float64),
            MOEAD_WEIGHT_EPSILON,
        )
        difference = np.abs(np.asarray(F, dtype=np.float64) - self.ideal_point)
        return np.max(difference / safe_weights, axis=1)


def das_dennis_directions(n_obj: int, partitions: int) -> NDArray[np.float64]:
    if partitions < 1:
        raise ValueError("Das-Dennis partitions must be positive")
    from pymoo.util.reference_direction import das_dennis  # type: ignore[import-untyped]

    directions = np.asarray(das_dennis(partitions, n_obj), dtype=np.float64)
    _validate_directions(directions, n_obj)
    return directions


def riesz_energy_directions(
    n_obj: int,
    n_points: int,
    seed: int = MOEAD_ENERGY_SEED,
) -> NDArray[np.float64]:
    if n_obj < 1 or n_points < 1:
        raise ValueError("Riesz energy needs positive dimensions and points")
    cached = DirectionCache.get((n_obj, n_points, seed))
    if cached is None:
        directions = np.asarray(
            RieszEnergyReferenceDirectionFactory(n_obj, n_points).do(
                random_state=np.random.default_rng(seed)
            ),
            dtype=np.float64,
        )
        _validate_directions(directions, n_obj)
        cached = directions
        DirectionCache[(n_obj, n_points, seed)] = directions
    return cached.copy()


def effective_reference_directions(
    method: str | None,
    n_obj: int,
    partitions: int | None = None,
    population_size: int | None = None,
) -> NDArray[np.float64]:
    if method == "das-dennis":
        if partitions is None:
            raise ValueError("Das-Dennis reference directions require partitions")
        return das_dennis_directions(n_obj, partitions)
    if method == "energy":
        points = population_size or MOEAD_POPULATION_SIZE
        return riesz_energy_directions(n_obj, points)
    raise ValueError(f"unsupported reference direction method: {method!r}")


def direction_count(
    n_obj: int,
    partitions: int | None,
    population_size: int | None,
) -> int:
    if population_size is not None:
        return population_size
    if partitions is not None:
        return comb(partitions + n_obj - 1, n_obj - 1)
    raise ValueError("MOEA/D requires partitions or population_size")


def _validate_directions(directions: NDArray[np.float64], n_obj: int) -> None:
    if directions.ndim != 2 or directions.shape[1] != n_obj:
        raise ValueError("reference directions must be a matrix with objective columns")
    if not np.isfinite(directions).all():
        raise ValueError("reference directions must be finite")
    if np.any(directions < 0):
        raise ValueError("reference directions must be nonnegative")
    if not np.allclose(directions.sum(axis=1), 1.0):
        raise ValueError("reference directions must lie on the unit simplex")
