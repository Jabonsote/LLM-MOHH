"""Structural branch tests for prototype experiment manifests."""

from copy import deepcopy

import pytest

from mohh.core.manifest_validation import (
    valid_dependencies,
    valid_payload,
    valid_provenance,
    valid_results,
)
from mohh.demo.demo import run_demo, save_run


def _payload() -> dict:
    from mohh.demo.demo import run_demo

    observation = run_demo("cx", 42)
    return {
        "run_id": "run",
        **observation,
        "content_sha256": "a" * 64,
    }


def test_valid_payload_accepts_persisted_manifest(tmp_path):
    import json

    path = save_run(tmp_path, run_demo("cx", 42))
    assert valid_payload(json.loads(path.read_text()))


def test_valid_payload_accepts_the_complete_structure():
    assert valid_payload(_payload())


@pytest.mark.parametrize("field", ["run_id", "python", "platform", "machine"])
def test_valid_payload_rejects_whitespace_identity_fields(field):
    payload = _payload()
    if field in {"python", "platform", "machine"}:
        payload["provenance"][field] = " "
    else:
        payload[field] = " "
    assert not valid_payload(payload)


def test_valid_results_rejects_inconsistent_vector_dimensions():
    assert not valid_results([[1, 2], [3]], [[1.0, 2.0], [2.0, 3.0]])


@pytest.mark.parametrize("value", [None, [], "manifest"])
def test_valid_payload_rejects_non_mapping_payloads(value):
    assert not valid_payload(value)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema_version", "other"),
        ("config_id", "not-a-hash"),
        ("experiment_id", None),
        ("evaluations", 0),
        ("generations", True),
        ("configuration", []),
        ("provenance", {}),
        ("dependencies", {"numpy": "1.0"}),
        ("solutions", []),
        ("front", [[1.0]]),
    ],
)
def test_valid_payload_rejects_invalid_field(field, value):
    payload = deepcopy(run_demo("cx", 42))
    payload[field] = value
    assert not valid_payload(payload)


@pytest.mark.parametrize("field", ["run_id", "content_sha256"])
def test_valid_payload_rejects_invalid_identity_fields(field):
    payload = _payload()
    payload[field] = "" if field == "run_id" else "not-a-hash"
    assert not valid_payload(payload)


@pytest.mark.parametrize("field", ["content_sha256", "extra"])
def test_valid_payload_requires_exact_top_level_keys(field):
    payload = _payload()
    if field == "content_sha256":
        del payload[field]
    else:
        payload[field] = True
    assert not valid_payload(payload)


@pytest.mark.parametrize("field", ["config_id", "experiment_id"])
@pytest.mark.parametrize("value", [None, "A" * 64, "0" * 63, "0" * 65])
def test_valid_payload_rejects_invalid_sha256_values(field, value):
    payload = _payload()
    payload[field] = value
    assert not valid_payload(payload)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, False),
        ({}, False),
        ({"numpy": "1", "pymoo": "2", "extra": "3"}, False),
        ({"numpy": "", "pymoo": "2"}, False),
        ({"numpy": "1", "pymoo": 2}, False),
        ({"numpy": "1", "pymoo": "2"}, True),
        ({"numpy": " ", "pymoo": "2"}, False),
    ],
)
def test_valid_dependencies_checks_type_keys_and_values(value, expected):
    assert valid_dependencies(value) is expected


def test_valid_provenance_requires_all_hash_and_text_fields():
    provenance = deepcopy(_payload()["provenance"])
    assert valid_provenance(provenance)

    del provenance["lock_sha256"]
    assert not valid_provenance(provenance)


@pytest.mark.parametrize("field", ["dataset_sha256", "code_sha256", "lock_sha256"])
def test_valid_provenance_rejects_invalid_checksums(field):
    provenance = deepcopy(_payload()["provenance"])
    provenance[field] = "g" * 64
    assert not valid_provenance(provenance)


@pytest.mark.parametrize(
    ("solutions", "front"),
    [
        (None, []),
        ([], []),
        ([[True]], [[1.0]]),
        ([[1]], [[float("inf")]]),
        ([[1]], [["1"]]),
        ([[1]], [[1.0], [2.0]]),
        ([[1]], [[10**400]]),
    ],
)
def test_valid_results_rejects_structural_type_and_alignment_errors(solutions, front):
    assert not valid_results(solutions, front)
