"""Content-addressed generated-operator artifact persistence."""

import json

import pytest

from mohh.infrastructure.ge_permutation_artifact import GEPermutationArtifact
from mohh.infrastructure.operator_artifact_store import OperatorArtifactStore
from mohh.infrastructure.permutation_source_artifact import (
    PermutationSourceArtifact,
)


def test_store_resolves_ge_artifacts_by_verified_content_id(tmp_path):
    artifact = GEPermutationArtifact.create(("cx", "pmx"))
    operators = tmp_path / "ge-run" / "operators"
    operators.mkdir(parents=True)
    (operators / f"{artifact.artifact_sha256}.json").write_text(
        json.dumps(artifact.to_payload()), encoding="utf-8"
    )

    resolved = OperatorArtifactStore((tmp_path / "ge-run",)).load(
        artifact.artifact_sha256
    )

    assert resolved == artifact


def test_store_resolves_llamea_source_artifact_by_verified_content_id(tmp_path):
    artifact = PermutationSourceArtifact.create(
        "def crossover(parent_a, parent_b, random_seed):\n"
        "    return parent_a, parent_b\n"
    )
    operators = tmp_path / "llamea-run" / "operators"
    operators.mkdir(parents=True)
    (operators / f"{artifact.artifact_sha256}.json").write_text(
        json.dumps(artifact.to_payload()), encoding="utf-8"
    )

    resolved = OperatorArtifactStore((tmp_path / "llamea-run",)).load(
        artifact.artifact_sha256
    )

    assert resolved == artifact


def test_store_rejects_artifact_content_bound_to_another_id(tmp_path):
    artifact = GEPermutationArtifact.create(("cx",))
    operators = tmp_path / "operators"
    operators.mkdir()
    (operators / f"{'0' * 64}.json").write_text(
        json.dumps(artifact.to_payload()), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="content does not match"):
        OperatorArtifactStore((operators,)).load("0" * 64)


def test_store_rejects_symlinked_operator_directory(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    (root / "operators").symlink_to(tmp_path, target_is_directory=True)

    with pytest.raises(ValueError, match="cannot be a symlink"):
        OperatorArtifactStore((root,)).load("0" * 64)
