"""Small helpers for publishing arrays with immutable backing storage."""

from typing import Any

import numpy as np
from numpy.typing import NDArray


def immutable_copy(values: Any, dtype: Any = None) -> NDArray[Any]:
    """Copy a numeric array onto immutable bytes, preventing write-flag resets."""
    owned = np.array(values, dtype=dtype, copy=True, order="C")
    return np.frombuffer(owned.tobytes(), dtype=owned.dtype).reshape(owned.shape)


def array_to_mapping(values: Any) -> dict[str, Any]:
    """Encode a numeric ndarray using the shared dtype/shape/data schema."""
    array = np.asarray(values)
    if array.dtype.hasobject:
        raise ValueError("object arrays cannot be persisted")
    return {
        "dtype": array.dtype.str,
        "shape": list(array.shape),
        "data": array.tolist(),
    }


def array_from_mapping(value: Any) -> NDArray[Any]:
    """Restore an array encoded by :func:`array_to_mapping`."""
    if not isinstance(value, dict) or set(value) != {"dtype", "shape", "data"}:
        raise ValueError("array payload must contain dtype, shape, and data")
    try:
        dtype = np.dtype(value["dtype"])
        shape = tuple(value["shape"])
        if any(type(size) is not int or size < 0 for size in shape):
            raise ValueError
        array = np.asarray(value["data"], dtype=dtype)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("invalid array payload") from error
    if array.shape != shape:
        raise ValueError("array payload shape does not match data")
    return array
