"""Strict offline reader for persisted final-evaluation observations."""

from __future__ import annotations

import base64
import binascii
import json
from dataclasses import fields
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mohh.evaluation.final_observation import FinalObservation

SUPPORTED_SCHEMAS = ("final-observations-8", "final-observations-7")
_ARRAY_FIELDS = ("initial_population", "initial_objectives")
_SCHEMA_8_REFERENCE_FIELDS = {
    "initial_population_sha256",
    "initial_objectives_sha256",
}
_SCHEMA_7_METADATA_FIELDS = {
    "initial_population_sha256",
    "initial_population_dtype",
    "initial_objectives_sha256",
}
_OBSERVATION_FIELDS = {item.name for item in fields(FinalObservation)}


def read_final_observations(path: str | Path) -> tuple[FinalObservation, ...]:
    """Read and validate a final-observations JSON artifact from disk."""
    try:
        with Path(path).open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read final-observations artifact: {error}") from error
    return observations_from_payload(payload)


def observations_from_payload(payload: Any) -> tuple[FinalObservation, ...]:
    """Validate an artifact payload and reconstruct its immutable observations."""
    if not isinstance(payload, dict):
        raise ValueError("final-observations artifact must be a JSON object")
    schema = payload.get("schema")
    if schema not in SUPPORTED_SCHEMAS:
        supported = ", ".join(SUPPORTED_SCHEMAS)
        raise ValueError(
            f"unsupported final-observations schema {schema!r}; supported: {supported}"
        )
    expected_payload_fields = (
        {"schema", "initial_arrays", "observations"}
        if schema == "final-observations-8"
        else {"schema", "observations"}
    )
    if payload.keys() != expected_payload_fields:
        raise ValueError(
            "final-observations artifact has unexpected or missing top-level fields"
        )
    rows = payload.get("observations")
    if (
        not isinstance(rows, list)
        or not rows
        or any(not isinstance(row, dict) for row in rows)
    ):
        raise ValueError("observations must be a nonempty JSON array of objects")
    if schema == "final-observations-8":
        _validate_row_fields(
            rows, _OBSERVATION_FIELDS - set(_ARRAY_FIELDS) | _SCHEMA_8_REFERENCE_FIELDS
        )
        arrays = _decode_shared_arrays(payload, rows)
        return tuple(_observation_from_v8(row, arrays) for row in rows)
    if "initial_arrays" in payload:
        raise ValueError("schema 7 must store initial arrays inline")
    _validate_row_fields(rows, _OBSERVATION_FIELDS | _SCHEMA_7_METADATA_FIELDS)
    return tuple(_observation_from_v7(row) for row in rows)


def _validate_row_fields(rows: list[dict[str, Any]], expected: set[str]) -> None:
    for index, row in enumerate(rows):
        missing = expected - row.keys()
        extra = row.keys() - expected
        if missing or extra:
            raise ValueError(
                f"observation {index} has invalid fields; "
                f"missing={sorted(missing)}, extra={sorted(extra)}"
            )


def _decode_shared_arrays(
    payload: dict[str, Any], rows: list[dict[str, Any]]
) -> dict[str, NDArray[Any]]:
    entries = payload.get("initial_arrays")
    if not isinstance(entries, dict):
        raise ValueError("schema 8 requires an initial_arrays object")
    if any(not _is_sha256(key) for key in entries):
        raise ValueError("initial_arrays keys must be lowercase SHA-256 digests")
    references = [row[field] for row in rows for field in _SCHEMA_8_REFERENCE_FIELDS]
    if any(value is not None and not _is_sha256(value) for value in references):
        raise ValueError("initial array references must be SHA-256 digests or null")
    referenced = {value for value in references if value is not None}
    missing = referenced - entries.keys()
    unreferenced = entries.keys() - referenced
    if missing:
        raise ValueError(f"missing initial array entries: {sorted(missing)}")
    if unreferenced:
        raise ValueError(f"unreferenced initial array entries: {sorted(unreferenced)}")
    decoded = {key: _decode_shared_array(key, entries[key]) for key in referenced}
    return decoded


def _decode_shared_array(key: Any, entry: Any) -> NDArray[Any]:
    if not _is_sha256(key):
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


def _observation_from_v8(
    row: dict[str, Any], arrays: dict[str, NDArray[Any]]
) -> FinalObservation:
    values = dict(row)
    for field, reference_field in zip(
        _ARRAY_FIELDS,
        ("initial_population_sha256", "initial_objectives_sha256"),
        strict=True,
    ):
        reference = values.pop(reference_field, None)
        values[field] = None if reference is None else arrays[reference]
    return _make_observation(values)


def _observation_from_v7(row: dict[str, Any]) -> FinalObservation:
    values = dict(row)
    population = _legacy_array(
        values.pop("initial_population", None),
        values.pop("initial_population_dtype", None),
        values.pop("initial_population_sha256", None),
        "initial_population",
    )
    objectives = _legacy_array(
        values.pop("initial_objectives", None),
        "<f8",
        values.pop("initial_objectives_sha256", None),
        "initial_objectives",
    )
    values["initial_population"] = population
    values["initial_objectives"] = objectives
    return _make_observation(values)


def _legacy_array(
    values: Any, dtype_value: Any, expected_digest: Any, name: str
) -> NDArray[Any] | None:
    if values is None:
        if dtype_value is not None or expected_digest is not None:
            raise ValueError(f"schema 7 {name} has metadata without array data")
        return None
    dtype = _numeric_dtype(dtype_value, name)
    try:
        array = np.asarray(values, dtype=dtype, order="C")
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"schema 7 {name} cannot be decoded") from error
    if not _is_sha256(expected_digest):
        raise ValueError(f"schema 7 {name} is missing a valid legacy SHA-256")
    if sha256(array.tobytes(order="C")).hexdigest() != expected_digest:
        raise ValueError(f"schema 7 {name} legacy SHA-256 mismatch")
    return array


def _make_observation(values: dict[str, Any]) -> FinalObservation:
    if any(
        key in values for key in _SCHEMA_8_REFERENCE_FIELDS | _SCHEMA_7_METADATA_FIELDS
    ):
        raise ValueError("observation contains unsupported array metadata fields")
    try:
        return FinalObservation(**values)
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid final observation: {error}") from error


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


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _shared_array_digest(dtype: str, shape: tuple[int, ...], raw: bytes) -> str:
    metadata = json.dumps([dtype, list(shape)], separators=(",", ":")).encode("ascii")
    digest = sha256(metadata + b"\0")
    digest.update(raw)
    return digest.hexdigest()
