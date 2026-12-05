"""Tests for the inert serialized LLaMEA permutation source contract."""

import json
from dataclasses import FrozenInstanceError
from hashlib import sha256

import pytest

from mohh.infrastructure.permutation_source_artifact import (
    PermutationSourceArtifact,
)

VALID_SOURCE = (
    "def crossover(parent_a, parent_b, random_seed):\n"
    "    return parent_a[:], parent_b[:]\n"
)


def test_artifact_round_trips_through_json_and_has_stable_hash():
    artifact = PermutationSourceArtifact.create(VALID_SOURCE)
    encoded = json.dumps(artifact.to_payload(), sort_keys=True)
    restored = PermutationSourceArtifact.from_payload(json.loads(encoded))

    assert restored == artifact
    assert restored.source_sha256 == sha256(artifact.source.encode()).hexdigest()
    assert restored.artifact_sha256 == artifact.artifact_sha256


def test_artifact_extracts_one_fenced_source_block_without_execution():
    fence = chr(96) * 3
    artifact = PermutationSourceArtifact.create(f"{fence}python\n{VALID_SOURCE}{fence}")

    assert artifact.source == VALID_SOURCE.strip()
    assert artifact.source_sha256 == sha256(artifact.source.encode()).hexdigest()


def test_artifact_does_not_execute_operator_body(capsys):
    source = (
        "def crossover(parent_a, parent_b, random_seed):\n"
        "    print('operator ran')\n"
        "    return parent_a[:], parent_b[:]\n"
    )

    PermutationSourceArtifact.create(source)

    assert capsys.readouterr().out == ""


def test_artifact_is_immutable_and_contains_no_executor():
    artifact = PermutationSourceArtifact.create(VALID_SOURCE)

    with pytest.raises(FrozenInstanceError):
        artifact.source = "changed"  # type: ignore[misc]
    assert set(artifact.to_payload()) == {
        "schema",
        "source",
        "source_sha256",
        "function_name",
    }


def test_artifact_rejects_content_hash_mismatch():
    payload = PermutationSourceArtifact.create(VALID_SOURCE).to_payload()
    payload["source"] = VALID_SOURCE.replace("parent_a", "first")

    with pytest.raises(ValueError, match="hash does not match"):
        PermutationSourceArtifact.from_payload(payload)


@pytest.mark.parametrize(
    ("source", "function_name", "message"),
    [
        ("def crossover(a, b):\n    return a, b\n", "crossover", "signature"),
        (VALID_SOURCE, "missing", "define one synchronous crossover"),
        (
            "def crossover(a, b, seed):\n    return a, b\nprint('run')\n",
            "crossover",
            "top-level execution",
        ),
        (
            "@print('run')\ndef crossover(a, b, seed):\n    return a, b\n",
            "crossover",
            "decorated or annotated",
        ),
        (
            "def crossover(a: print('run'), b, seed):\n    return a, b\n",
            "crossover",
            "annotations",
        ),
        (
            "def crossover(a, b, seed):\n    return a, b\n"
            "def helper(value=print('run')):\n    return value\n",
            "crossover",
            "defaults",
        ),
    ],
)
def test_artifact_rejects_invalid_function_contract(source, function_name, message):
    with pytest.raises(ValueError, match=message):
        PermutationSourceArtifact.create(source, function_name)


def test_artifact_rejects_noncanonical_or_unknown_payload_fields():
    payload = PermutationSourceArtifact.create(VALID_SOURCE).to_payload()
    payload["unexpected"] = "value"

    with pytest.raises(ValueError, match="invalid structure"):
        PermutationSourceArtifact.from_payload(payload)


def test_artifact_rejects_wrong_schema_and_non_sha256_digest():
    with pytest.raises(ValueError, match="SHA-256"):
        PermutationSourceArtifact(VALID_SOURCE, "not-a-digest")

    payload = PermutationSourceArtifact.create(VALID_SOURCE).to_payload()
    payload["schema"] = "future-schema"

    with pytest.raises(ValueError, match="unsupported"):
        PermutationSourceArtifact.from_payload(payload)


def test_artifact_rejects_imports_without_executing_source():
    source = "import os\ndef crossover(a, b, seed):\n    return a, b\n"

    with pytest.raises(ValueError, match="cannot import"):
        PermutationSourceArtifact.create(source)
