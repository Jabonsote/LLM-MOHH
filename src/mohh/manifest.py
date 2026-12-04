"""Local publication and verification of prototype experiment manifests."""

import hashlib
import json
import uuid
from pathlib import Path
from typing import Any

import rfc8785

from mohh.identity import config_id, experiment_id
from mohh.storage import write_new_text


def save_run(directory: Path, observation: dict[str, Any]) -> Path:
    """Publish a new manifest without overwriting an earlier run."""
    if not directory.is_dir():
        raise ValueError("output directory must already exist")
    if observation.get("experiment_id") is None:
        raise ValueError("repository lockfile is required to save a verifiable run")
    payload = {"run_id": str(uuid.uuid4()), **observation}
    payload["content_sha256"] = manifest_hash(payload)
    serialized = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    path = directory / f"{payload['run_id']}.json"
    write_new_text(path, serialized)
    return path


def manifest_hash(payload: dict[str, Any]) -> str:
    content = {key: value for key, value in payload.items() if key != "content_sha256"}
    encoded = json.dumps(
        content,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verify_run(path: Path) -> bool:
    """Verify manifest structure, identities, and synthetic data provenance."""
    try:
        with path.open(encoding="utf-8") as stream:
            payload = json.load(stream)
        if not _valid_payload(payload):
            return False
        provenance = payload["provenance"]
        config = payload["configuration"]
        data_hash = hashlib.sha256(
            rfc8785.dumps({"distance": config["distance"], "flows": config["flows"]})
        ).hexdigest()
        expected = experiment_id(
            config,
            dataset_sha256=provenance["dataset_sha256"],
            code_sha256=provenance["code_sha256"],
            lock_sha256=provenance["lock_sha256"],
        )
        return bool(
            data_hash == provenance["dataset_sha256"]
            and payload["experiment_id"] == expected
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _valid_payload(payload: Any) -> bool:
    if not isinstance(payload, dict) or payload.get("content_sha256") != manifest_hash(
        payload
    ):
        return False
    required = {
        "run_id",
        "schema_version",
        "config_id",
        "experiment_id",
        "configuration",
        "provenance",
        "dependencies",
        "evaluations",
        "generations",
        "solutions",
        "front",
    }
    if set(payload) != required | {"content_sha256"}:
        return False
    if payload["schema_version"] != "prototype-1":
        return False
    if not all(_sha256(payload[name]) for name in ("config_id", "experiment_id")):
        return False
    if not isinstance(payload["configuration"], dict):
        return False
    if payload["config_id"] != config_id(payload["configuration"]):
        return False
    if not _positive_int(payload["evaluations"]) or not _positive_int(
        payload["generations"]
    ):
        return False
    if not _valid_provenance(payload["provenance"]):
        return False
    if not _valid_dependencies(payload["dependencies"]):
        return False
    return _valid_results(payload["solutions"], payload["front"])


def _valid_provenance(value: Any) -> bool:
    required = {
        "dataset_sha256",
        "code_sha256",
        "lock_sha256",
        "python",
        "platform",
        "machine",
    }
    return (
        isinstance(value, dict)
        and set(value) == required
        and all(
            isinstance(value[key], str) and value[key]
            for key in ("python", "platform", "machine")
        )
        and all(
            _sha256(value[key])
            for key in ("dataset_sha256", "code_sha256", "lock_sha256")
        )
    )


def _valid_dependencies(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and set(value) == {"numpy", "pymoo"}
        and all(isinstance(item, str) and item for item in value.values())
    )


def _valid_results(solutions: Any, front: Any) -> bool:
    if not isinstance(solutions, list) or not isinstance(front, list):
        return False
    if not solutions or len(solutions) != len(front):
        return False
    if not all(_integer_vector(item) for item in solutions):
        return False
    return all(_finite_vector(item) for item in front)


def _sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _integer_vector(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(item, int) and not isinstance(item, bool) for item in value)
    )


def _finite_vector(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(
            isinstance(item, (int, float))
            and not isinstance(item, bool)
            and float(item) == float(item)
            and abs(float(item)) != float("inf")
            for item in value
        )
    )
