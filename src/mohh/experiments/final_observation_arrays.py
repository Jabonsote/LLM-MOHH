"""Decode and verify arrays embedded in final-observation artifacts."""

from __future__ import annotations

import base64
import binascii
import json
from hashlib import sha256
from typing import Any

import numpy as np
from numpy.typing import NDArray


def decode_shared_arrays(
    payload: dict[str, Any],
    rows: list[dict[str, Any]],
    reference_fields: set[str],
) -> dict[str, NDArray[Any]]:
    """Decode content-addressed initial arrays referenced by observation rows."""
    entries = payload.get("initial_arrays")
    if not isinstance(entries, dict):
        raise ValueError("schema 8 requires an initial_arrays object")
    if any(not is_sha256(key) for key in entries):
        raise ValueError("initial_arrays keys must be lowercase SHA-256 digests")
    references = [row[field] for row in rows for field in reference_fields]
    if any(value is not None and not is_sha256(value) for value in references):
        raise ValueError("initial array references must be SHA-256 digests or null")
    referenced = {value for value in references if value is not None}
    missing = referenced - entries.keys()
    unreferenced = entries.keys() - referenced
    if missing:
        raise ValueError(f"missing initial array entries: {sorted(missing)}")
    if unreferenced:
        raise ValueError(f"unreferenced initial array entries: {sorted(unreferenced)}")
    return {key: _decode_shared_array(key, entries[key]) for key in referenced}


def legacy_array(
    values: Any, dtype_value: Any, expected_digest: Any, name: str
) -> NDArray[Any] | None:
    """Decode a schema-7 inline array and verify its recorded digest."""
    if values is None:
        if dtype_value is not None or expected_digest is not None:
            raise ValueError(f"schema 7 {name} has metadata without array data")
        return None
    dtype = _numeric_dtype(dtype_value, name)
    try:
        array = np.asarray(values, dtype=dtype, order="C")
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"schema 7 {name} cannot be decoded") from error
    if not is_sha256(expected_digest):
        raise ValueError(f"schema 7 {name} is missing a valid legacy SHA-256")
    if sha256(array.tobytes(order="C")).hexdigest() != expected_digest:
        raise ValueError(f"schema 7 {name} legacy SHA-256 mismatch")
    return array


def is_sha256(value: Any) -> bool:
    """Return whether a value is a lowercase SHA-256 digest."""
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _decode_shared_array(key: Any, entry: Any) -> NDArray[Any]:
    if not is_sha256(key):
        raise ValueError(f"invalid initial array reference {key!r}")
    if not isinstance(entry, dict) or set(entry) != {"dtype", "shape", "base64"}:
        raise ValueError(f"initial array {key} must contain dtype, shape, and base64")
    dtype = _numeric_dtype(entry["dtype"], key)
    if entry["dtype"] != dtype.str:
        raise ValueError(f"initial array {key} dtype is not in canonical NumPy form")
    shape = _shape(entry["shape"], key)
    encoded = entry["base64"]
    if not isinstance(encoded, str):
        raise ValueError(f"initial array {key} base64 value must be a string")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as error:
        raise ValueError(f"initial array {key} has invalid base64 data") from error
    expected_bytes = dtype.itemsize * _element_count(shape)
    if len(raw) != expected_bytes:
        raise ValueError(
            f"initial array {key} byte length does not match dtype and shape"
        )
    if _shared_array_digest(dtype.str, shape, raw) != key:
        raise ValueError(f"initial array {key} SHA-256 mismatch")
    return np.frombuffer(raw, dtype=dtype).reshape(shape).copy(order="C")


def _numeric_dtype(value: Any, label: Any) -> np.dtype[Any]:
    if not isinstance(value, str):
        raise ValueError(f"array {label} dtype must be a NumPy dtype string")
    try:
        dtype = np.dtype(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"array {label} has invalid dtype {value!r}") from error
    if dtype.hasobject or dtype.fields is not None or dtype.kind not in "iuf":
        raise ValueError(f"array {label} dtype must be a plain real numeric dtype")
    return dtype


def _shape(value: Any, label: str) -> tuple[int, ...]:
    if (
        not isinstance(value, list)
        or not value
        or any(type(size) is not int or size < 1 for size in value)
    ):
        raise ValueError(f"array {label} shape must contain positive integers")
    return tuple(value)


def _element_count(shape: tuple[int, ...]) -> int:
    count = 1
    for size in shape:
        count *= size
    return count


def _shared_array_digest(dtype: str, shape: tuple[int, ...], raw: bytes) -> str:
    metadata = json.dumps([dtype, list(shape)], separators=(",", ":")).encode("ascii")
    digest = sha256(metadata + b"\0")
    digest.update(raw)
    return digest.hexdigest()
