"""Strict offline reader for persisted final-evaluation observations."""

from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path
from typing import Any

from mohh.evaluation.final_observation import FinalObservation
from mohh.experiments.final_observation_arrays import (
    decode_shared_arrays,
    legacy_array,
)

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
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("observations must be a JSON array of objects")
    if schema == "final-observations-8":
        _validate_row_fields(
            rows, _OBSERVATION_FIELDS - set(_ARRAY_FIELDS) | _SCHEMA_8_REFERENCE_FIELDS
        )
        arrays = decode_shared_arrays(payload, rows, _SCHEMA_8_REFERENCE_FIELDS)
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


def _observation_from_v8(
    row: dict[str, Any], arrays: dict[str, Any]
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
    population = legacy_array(
        values.pop("initial_population", None),
        values.pop("initial_population_dtype", None),
        values.pop("initial_population_sha256", None),
        "initial_population",
    )
    objectives = legacy_array(
        values.pop("initial_objectives", None),
        "<f8",
        values.pop("initial_objectives_sha256", None),
        "initial_objectives",
    )
    values["initial_population"] = population
    values["initial_objectives"] = objectives
    return _make_observation(values)


def _make_observation(values: dict[str, Any]) -> FinalObservation:
    if any(
        key in values for key in _SCHEMA_8_REFERENCE_FIELDS | _SCHEMA_7_METADATA_FIELDS
    ):
        raise ValueError("observation contains unsupported array metadata fields")
    try:
        return FinalObservation(**values)
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid final observation: {error}") from error
