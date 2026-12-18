"""Front consolidation and validation for historical archives."""

from collections.abc import Iterable, Mapping

import numpy as np
from numpy.typing import NDArray

from mohh.core.fronts import nadir as nadir
from mohh.core.fronts import nondominated


def consolidate(fronts: Iterable[NDArray[np.float64]]) -> NDArray[np.float64]:
    """Combine candidate fronts into one nondominated consolidated front."""
    values = list(fronts)
    if not values:
        raise ValueError("archive must contain at least one front")
    combined = np.vstack(values)
    # A single row cannot be dominated by anything else, so it is returned
    # as-is; two or more rows are nondominated-filtered. The previous
    # update_front(combined[:1], combined[1:]) computed exactly this: it
    # re-vstacked the same rows and called nondominated on them.
    return nondominated(combined) if len(combined) > 1 else combined


def validate_derived_values(
    fronts: Mapping[str, NDArray[np.float64]],
    consolidated_front: NDArray[np.float64],
    reference: NDArray[np.float64],
) -> None:
    """Verify that consolidated front and nadir match the stored fronts."""
    if not fronts:
        if consolidated_front.shape != (0, 0) or reference.shape != (0,):
            raise ValueError("empty archive derived values are inconsistent")
        return
    if consolidated_front.ndim != 2 or consolidated_front.shape[0] == 0:
        raise ValueError("archive consolidated front is invalid")
    if reference.ndim != 1 or reference.shape[0] != consolidated_front.shape[1]:
        raise ValueError("archive nadir shape is invalid")
    expected = consolidate(fronts.values())
    if not np.array_equal(consolidated_front, expected):
        raise ValueError("archive consolidated front is inconsistent")
    if not np.array_equal(reference, nadir(expected)):
        raise ValueError("archive nadir is inconsistent")


def front(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Coerce a candidate front to a finite nonempty float matrix."""
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 2 or result.shape[0] == 0 or not np.isfinite(result).all():
        raise ValueError("front must be a nonempty finite matrix")
    return result
