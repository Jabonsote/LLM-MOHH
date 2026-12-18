"""Reference points for the Morales ranking protocol."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

MORALES_REFERENCE_MULTIPLIER = 1.1


def morales_reference(nadir: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the paper's HV reference: ``nadir(CNDF) * 1.1``."""
    return np.asarray(nadir, dtype=np.float64) * MORALES_REFERENCE_MULTIPLIER
