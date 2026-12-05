"""Strict offline reader tests for final-observations artifacts."""

from __future__ import annotations

import base64
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from mohh.evaluation.final_observation import FinalObservation
from mohh.experiments import read_final_observations
from mohh.experiments.final_artifact_payloads import raw_observations_payload


def _observation() -> FinalObservation:
    return FinalObservation(
        candidate_id="candidate-1",
        method="cx",
        instance_id="instance-1",
        instance_sha256="a" * 64,
        dataset_split="synthetic",
        repetition=0,
        run_id="run-1",
        seed=11,
        evaluator_moea_id="moead",
        budget_id="budget-1",
        requested_generations=2,
        objective_evaluations=4,
        completed_generations=1,
        population_size=2,
        front=np.asarray([[1.0, 2.0], [3.0, 1.0]]),
        initial_population=np.asarray([[0, 1], [1, 0]], dtype=np.int32),
        initial_objectives=np.asarray([[1.0, 2.0], [2.0, 1.0]], dtype=np.float64),
    )


def _payload() -> dict[str, object]:
    return raw_observations_payload((_observation(),))


def _write(tmp_path: Path, payload: dict[str, object]) -> Path:
    path = tmp_path / "observations.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _to_schema_7(payload: dict[str, object]) -> dict[str, object]:
    converted = copy.deepcopy(payload)
    converted["schema"] = "final-observations-7"
    arrays = converted.pop("initial_arrays")
    row = converted["observations"][0]
    for name in ("initial_population", "initial_objectives"):
        digest_field = f"{name}_sha256"
        reference = row.pop(digest_field)
        row[name] = (
            None
            if reference is None
            else np.frombuffer(
                base64.b64decode(arrays[reference]["base64"]),
                dtype=np.dtype(arrays[reference]["dtype"]),
            )
            .reshape(arrays[reference]["shape"])
            .tolist()
        )
        if name == "initial_population":
            row["initial_population_dtype"] = (
                None if reference is None else arrays[reference]["dtype"]
            )
        row[digest_field] = (
            None
            if reference is None
            else hashlib.sha256(
                np.asarray(
                    row[name], dtype=np.dtype(arrays[reference]["dtype"])
                ).tobytes(order="C")
            ).hexdigest()
        )
    return converted


def test_schema_8_round_trip_reconstructs_arrays_and_observation(
    tmp_path: Path,
) -> None:
    restored = read_final_observations(_write(tmp_path, _payload()))

    assert len(restored) == 1
    assert restored[0].candidate_id == "candidate-1"
    np.testing.assert_array_equal(restored[0].front, _observation().front)
    np.testing.assert_array_equal(
        restored[0].initial_population, _observation().initial_population
    )
    assert restored[0].initial_population.dtype == np.dtype(np.int32)
    assert not restored[0].initial_population.flags.writeable


def test_schema_7_inline_arrays_and_legacy_hashes_are_supported(
    tmp_path: Path,
) -> None:
    restored = read_final_observations(_write(tmp_path, _to_schema_7(_payload())))

    np.testing.assert_array_equal(
        restored[0].initial_population, _observation().initial_population
    )
    np.testing.assert_array_equal(
        restored[0].initial_objectives, _observation().initial_objectives
    )
    assert restored[0].initial_population.dtype == np.dtype(np.int32)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("missing", "missing initial array entries"),
        ("unreferenced", "unreferenced initial array entries"),
        ("corrupt", "SHA-256 mismatch"),
        ("shape", "byte length does not match"),
        ("dtype", "plain real numeric dtype"),
        ("complex", "plain real numeric dtype"),
        ("base64", "invalid base64"),
    ],
)
def test_schema_8_rejects_missing_unreferenced_or_corrupt_arrays(
    tmp_path: Path, mutation: str, message: str
) -> None:
    payload = _payload()
    arrays = payload["initial_arrays"]
    array_id = next(iter(arrays))
    if mutation == "missing":
        del arrays[array_id]
    elif mutation == "unreferenced":
        arrays["0" * 64] = copy.deepcopy(arrays[array_id])
    elif mutation == "corrupt":
        raw = base64.b64decode(arrays[array_id]["base64"])
        arrays[array_id]["base64"] = base64.b64encode(
            bytes([raw[0] ^ 1]) + raw[1:]
        ).decode("ascii")
    elif mutation == "shape":
        arrays[array_id]["shape"] = [99, 99]
    elif mutation == "dtype":
        arrays[array_id]["dtype"] = "|O"
    elif mutation == "complex":
        arrays[array_id]["dtype"] = "<c16"
    elif mutation == "base64":
        arrays[array_id]["base64"] = "%%%"

    with pytest.raises(ValueError, match=message):
        read_final_observations(_write(tmp_path, payload))


def test_schema_8_rejects_non_digest_references(tmp_path: Path) -> None:
    payload = _payload()
    payload["observations"][0]["initial_population_sha256"] = "not-a-digest"

    with pytest.raises(ValueError, match="references must be SHA-256"):
        read_final_observations(_write(tmp_path, payload))


def test_schema_7_rejects_legacy_hash_mismatch(tmp_path: Path) -> None:
    payload = _to_schema_7(_payload())
    payload["observations"][0]["initial_population_sha256"] = "0" * 64

    with pytest.raises(ValueError, match="legacy SHA-256 mismatch"):
        read_final_observations(_write(tmp_path, payload))


def test_reader_reports_supported_schemas(tmp_path: Path) -> None:
    payload = _payload()
    payload["schema"] = "final-observations-6"

    with pytest.raises(
        ValueError,
        match="supported: final-observations-8, final-observations-7",
    ):
        read_final_observations(_write(tmp_path, payload))


def test_reader_rejects_invalid_observation_fields(tmp_path: Path) -> None:
    payload = _payload()
    del payload["observations"][0]["candidate_id"]

    with pytest.raises(ValueError, match="invalid fields"):
        read_final_observations(_write(tmp_path, payload))


def test_reader_rejects_empty_observation_artifact(tmp_path: Path) -> None:
    payload = _payload()
    payload["observations"] = []
    payload["initial_arrays"] = {}

    with pytest.raises(ValueError, match="nonempty JSON array"):
        read_final_observations(_write(tmp_path, payload))
