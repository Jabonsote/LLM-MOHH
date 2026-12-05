"""Small helpers for publishing arrays with immutable backing storage."""

from typing import Any

import numpy as np
from numpy.typing import NDArray


def immutable_copy(values: Any, dtype: Any = None) -> NDArray[Any]:
    """Copy a numeric array onto immutable bytes, preventing write-flag resets."""
    owned = np.array(values, dtype=dtype, copy=True, order="C")
    return np.frombuffer(owned.tobytes(), dtype=owned.dtype).reshape(owned.shape)
