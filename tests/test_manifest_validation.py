"""Contract tests for experiment manifest structure validation."""

from copy import deepcopy

import pytest

from mohh.demo import run_demo, save_run
from mohh.manifest_validation import (
    valid_dependencies,
    valid_payload,
    valid_provenance,
    valid_results,
)


def test_valid_payload_accepts_persisted_manifest(tmp_path):
    import json

    path = save_run(tmp_path, run_demo("cx", 42))
    assert valid_payload(json.loads(path.read_text()))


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


@pytest.mark.parametrize(
    "value",
    [None, {}, {"numpy": "1.0"}, {"numpy": "", "pymoo": "1.0"}],
)
def test_valid_dependencies_rejects_incomplete_or_empty_values(value):
    assert not valid_dependencies(value)


def test_valid_provenance_requires_hashes_and_environment_fields():
    provenance = run_demo("cx", 42)["provenance"]
    assert valid_provenance(provenance)
    provenance.pop("lock_sha256")
    assert not valid_provenance(provenance)


@pytest.mark.parametrize(
    ("solutions", "front"),
    [([], [[1.0]]), ([[1]], []), ([[1, True]], [[1.0, 2.0]])],
)
def test_valid_results_requires_aligned_nonempty_vectors(solutions, front):
    assert not valid_results(solutions, front)
