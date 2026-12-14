"""Load generated operator artifacts by their verified content identity."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from mohh.infrastructure.ge_permutation_artifact import GEPermutationArtifact
from mohh.infrastructure.permutation_source_artifact import (
    PermutationSourceArtifact,
)

OperatorArtifact = GEPermutationArtifact | PermutationSourceArtifact


class OperatorArtifactStore:
    """Resolve immutable operator artifacts from experiment run directories."""

    def __init__(self, roots: Sequence[Path]) -> None:
        if not roots or any(not isinstance(root, Path) for root in roots):
            raise ValueError("operator artifact roots must be a nonempty path sequence")
        self._roots = tuple(root.resolve() for root in roots)

    def load(self, artifact_sha256: str) -> OperatorArtifact:
        """Read and verify a GE or LLaMEA artifact without executing its source."""
        if not _is_sha256(artifact_sha256):
            raise ValueError("operator artifact ID must be a lowercase SHA-256 digest")
        artifacts = []
        for root in self._roots:
            artifacts.extend(_load_from_root(root, artifact_sha256))
        if not artifacts:
            raise ValueError(f"operator artifact {artifact_sha256} was not found")
        if any(artifact != artifacts[0] for artifact in artifacts[1:]):
            raise ValueError("operator artifact ID resolves to conflicting content")
        return artifacts[0]


def _load_from_root(root: Path, artifact_sha256: str) -> list[OperatorArtifact]:
    nested_directory = root / "operators"
    if nested_directory.is_symlink():
        raise ValueError("operator artifact directory cannot be a symlink")
    paths = (
        list(nested_directory.rglob(f"{artifact_sha256}.json"))
        if nested_directory.is_dir()
        else []
    )
    paths.append(root / f"{artifact_sha256}.json")
    artifacts = []
    seen_paths: set[Path] = set()
    for path in paths:
        if not path.exists():
            continue
        if path.is_symlink() or not path.is_file():
            raise ValueError("operator artifact must be a regular file")
        resolved = path.resolve()
        if not resolved.is_relative_to(root):
            raise ValueError("operator artifact must remain within its root")
        if resolved in seen_paths:
            continue
        seen_paths.add(resolved)
        artifact = _decode_artifact(path)
        if artifact.artifact_sha256 != artifact_sha256:
            raise ValueError("operator artifact content does not match its ID")
        artifacts.append(artifact)
    return artifacts


def _decode_artifact(path: Path) -> OperatorArtifact:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read operator artifact {path.name}") from error
    if not isinstance(payload, dict):
        raise ValueError("operator artifact must be a JSON object")
    schema = payload.get("schema")
    if schema == "ge-permutation-composition-1":
        return GEPermutationArtifact.from_payload(payload)
    if schema == "llamea-permutation-source-1":
        return PermutationSourceArtifact.from_payload(payload)
    raise ValueError(f"unsupported operator artifact schema {schema!r}")


def _is_sha256(value: str) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )
