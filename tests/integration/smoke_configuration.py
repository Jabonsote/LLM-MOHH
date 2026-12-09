"""Pinned configuration and dataset selection for reduced integration runs."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

from mohh.search.llamea import LlmGenerationConfig
from tests.integration.smoke_searches import MOEA

TEST_DIRECTORY = Path("plan/ref-cluster/datasets/mqap_original/test")
REFERENCE_CHECKOUT = pytest.mark.skipif(
    not TEST_DIRECTORY.is_dir(),
    reason="reference cluster checkout is not available",
)
DATASET_MANIFEST_PATH = Path("configs/validation/mqap-original-test-smoke.json")
GRAMMAR_PATH = Path("configs/validation/ge-final-smoke.bnf")
LLM_CONFIG_PATH = Path("configs/validation/llamea-local-smoke.json")


def selected_test_instances(directory: Path) -> list[Path]:
    """Resolve a fixed, hash-checked subset of the reserved test split."""
    if directory.resolve() != TEST_DIRECTORY.resolve():
        raise ValueError("final smoke accepts only the configured held-out test split")
    manifest = read_json(DATASET_MANIFEST_PATH)
    if not _is_test_manifest(manifest):
        raise ValueError("smoke dataset manifest must declare the held-out test split")
    entries = manifest.get("instances")
    if not isinstance(entries, list) or not entries:
        raise ValueError("smoke dataset manifest must list instances")
    files = [_resolve_manifest_entry(directory, entry) for entry in entries]
    if len({path.name for path in files}) != len(files):
        raise ValueError("smoke dataset manifest contains duplicate instances")
    return files


def resolved_config(
    files: list[Path], llm_config: LlmGenerationConfig
) -> dict[str, Any]:
    return {
        "schema": "final-evaluation-smoke-1",
        "dataset": {
            "id": "mqap_original",
            "split": "test",
            "manifest_sha256": _hash_file(DATASET_MANIFEST_PATH),
            "instances": [
                {"id": path.name, "sha256": _hash_file(path)} for path in files
            ],
        },
        "grammar_sha256": _hash_file(GRAMMAR_PATH),
        "moea": {
            "name": "moead",
            "parameters": {
                **asdict(MOEA),
                "evaluation_budgets": list(MOEA.evaluation_budgets),
            },
        },
        "repetitions": 2,
        "seeds": "42 + instance_index + 100 * repetition",
        "llm": llm_config.to_mapping(),
    }


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("configuration must contain a JSON object")
    return value


def _is_test_manifest(manifest: dict[str, Any]) -> bool:
    return (
        manifest.get("schema") == "dataset-subset-1"
        and manifest.get("dataset_id") == "mqap_original"
        and manifest.get("split") == "test"
    )


def _resolve_manifest_entry(directory: Path, entry: object) -> Path:
    if not isinstance(entry, dict):
        raise ValueError("smoke dataset manifest entries must be objects")
    name, expected_hash = entry.get("id"), entry.get("sha256")
    if (
        not isinstance(name, str)
        or Path(name).name != name
        or not isinstance(expected_hash, str)
        or len(expected_hash) != 64
    ):
        raise ValueError("smoke dataset manifest contains an invalid instance id")
    path = directory / name
    if not path.is_file() or _hash_file(path) != expected_hash:
        raise ValueError(f"smoke test instance does not match manifest: {name}")
    return path


def _hash_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
