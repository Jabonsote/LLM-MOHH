"""Publish and verify content-addressed GE representative operators."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mohh.core.storage import write_new_bytes
from mohh.infrastructure.ge_permutation_artifact import GEPermutationArtifact

_REPRESENTATIVES = ("Best", "Middle", "Worst")


def publish_ge_operator_artifacts(directory: Path, result: dict[str, Any]) -> None:
    """Persist each declared GE representative under its content digest."""
    artifacts = _artifacts_from_result(result)
    operators = directory / "operators"
    if operators.is_symlink():
        raise ValueError("GE operator artifact directory cannot be a symlink")
    generation = result.get("generations")
    if type(generation) is not int or generation < 0:
        raise ValueError("GE result is missing a valid final generation")
    operators = operators / f"generation-{generation:04d}"
    operators.mkdir(parents=True, exist_ok=True)
    for artifact in artifacts.values():
        path = operators / f"{artifact.artifact_sha256}.json"
        content = _json_bytes(artifact.to_payload())
        try:
            write_new_bytes(path, content)
        except FileExistsError:
            if path.read_bytes() != content:
                raise ValueError("GE operator artifact path contains conflicting data")
    elite = directory / "operators" / "elite"
    elite.mkdir(parents=True, exist_ok=True)
    for name, artifact in artifacts.items():
        (elite / f"{name}.json").write_bytes(_json_bytes(artifact.to_payload()))


def verify_ge_operator_artifacts(directory: Path, result: dict[str, Any]) -> bool:
    """Verify run-to-candidate bindings and every representative artifact."""
    artifacts = _artifacts_from_result(result)
    operators = directory / "operators"
    if operators.is_symlink() or not operators.is_dir():
        return False
    generation = result.get("generations")
    if type(generation) is not int or generation < 0:
        return False
    operators = operators / f"generation-{generation:04d}"
    expected_names = {
        f"{artifact.artifact_sha256}.json" for artifact in artifacts.values()
    }
    if {path.name for path in operators.iterdir()} != expected_names:
        return False
    for artifact in artifacts.values():
        path = operators / f"{artifact.artifact_sha256}.json"
        if (
            path.is_symlink()
            or not path.is_file()
            or not path.resolve().is_relative_to(directory.resolve())
        ):
            return False
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            loaded = GEPermutationArtifact.from_payload(payload)
        except (
            OSError,
            UnicodeDecodeError,
            json.JSONDecodeError,
            TypeError,
            ValueError,
        ):
            return False
        if loaded != artifact:
            return False
    return True


def _artifacts_from_result(
    result: dict[str, Any],
) -> dict[str, GEPermutationArtifact]:
    records = result.get("operator_artifacts")
    representatives = result.get("representatives")
    population = result.get("population")
    historical_population = result.get("historical_population", [])
    if (
        not isinstance(records, dict)
        or set(records) != set(_REPRESENTATIVES)
        or not isinstance(representatives, dict)
        or not isinstance(population, list)
        or not isinstance(historical_population, list)
    ):
        raise ValueError("GE result is missing representative operator identities")
    candidates = {
        item.get("candidate_id"): item
        for item in (*population, *historical_population)
        if isinstance(item, dict) and isinstance(item.get("candidate_id"), str)
    }
    artifacts = {}
    for representative in _REPRESENTATIVES:
        record = records[representative]
        if (
            not isinstance(record, dict)
            or set(record) != {"candidate_id", "operator_artifact_id"}
            or record["candidate_id"] != representatives.get(representative.casefold())
        ):
            raise ValueError("GE representative operator identity is inconsistent")
        individual = candidates.get(record["candidate_id"])
        phenotype = individual.get("phenotype") if individual is not None else None
        if not isinstance(phenotype, (list, tuple)) or any(
            not isinstance(name, str) for name in phenotype
        ):
            raise ValueError("GE representative phenotype is invalid")
        artifact = GEPermutationArtifact.create(tuple(phenotype))
        if record["operator_artifact_id"] != artifact.artifact_sha256:
            raise ValueError("GE representative artifact ID does not match phenotype")
        artifacts[representative] = artifact
    return artifacts


def _json_bytes(value: Mapping[str, object]) -> bytes:
    return (json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + "\n").encode(
        "utf-8"
    )
