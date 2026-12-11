"""Local publication and verification of prototype experiment manifests."""

import hashlib
import json
import uuid
from pathlib import Path
from typing import Any

import rfc8785

from mohh.core.identity import experiment_id
from mohh.core.manifest_validation import valid_payload
from mohh.core.storage import write_new_text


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
    """Hash a manifest payload canonically, ignoring any stored checksum.

    The ``content_sha256`` entry is excluded so the digest can be recomputed
    from a published manifest. Keys are sorted and the encoding is compact and
    UTF-8, making the digest independent of insertion order and of the
    indented serialization written to disk. Raises ``ValueError`` if the
    payload contains non-finite numbers or values JSON cannot encode.
    """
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
            payload = json.load(stream, object_pairs_hook=_reject_duplicates)
        checksum_valid = isinstance(payload, dict) and payload.get(
            "content_sha256"
        ) == manifest_hash(payload)
        if not checksum_valid or not valid_payload(payload):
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


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject ambiguous JSON objects before structural verification."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate manifest key: {key}")
        result[key] = value
    return result
