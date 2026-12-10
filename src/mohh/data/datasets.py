"""Build verifiable split manifests from locally supplied instance files."""

import hashlib
from pathlib import Path
from typing import Any

import rfc8785


def build_manifest(root: Path, entries: list[dict[str, str]]) -> dict[str, Any]:
    """Hash each file; reject duplicate IDs and cross-split content overlap.

    Input paths are relative to root. A historical filename is not an identity:
    separate IDs may have the same filename if their contents differ.
    """
    root = root.resolve(strict=True)
    records: list[dict[str, str]] = []
    ids: set[str] = set()
    hashes: dict[str, str] = {}
    for entry in entries:
        if set(entry) != {"id", "path", "split"}:
            raise ValueError("each instance requires id, path and split")
        if not all(isinstance(value, str) for value in entry.values()):
            raise ValueError("instance fields must be strings")
        identifier, relative, split = entry["id"], entry["path"], entry["split"]
        if not identifier.strip() or identifier in ids:
            raise ValueError("instance IDs must be unique and nonempty")
        if split not in {"train", "test", "synthetic"}:
            raise ValueError("split must be train, test, or synthetic")
        relative_path = Path(relative)
        if relative_path.is_absolute():
            raise ValueError("instance path must be relative")
        path = (root / relative_path).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(
                "instance path must point to a file inside the dataset root"
            )
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in hashes and hashes[digest] != split:
            raise ValueError("identical content occurs in different splits")
        hashes[digest] = split
        ids.add(identifier)
        records.append({**entry, "sha256": digest})
    payload: Any = {"schema_version": "1.0.0", "instances": records}
    return {
        **payload,
        "dataset_sha256": hashlib.sha256(rfc8785.dumps(payload)).hexdigest(),
    }


def verify_manifest(root: Path, manifest: dict[str, Any]) -> bool:
    """Re-read instance files and compare all fields and content hashes."""
    try:
        entries = [
            {key: record[key] for key in ("id", "path", "split")}
            for record in manifest["instances"]
        ]
        return manifest == build_manifest(root, entries)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def matches_split_counts(manifest: dict[str, Any], *, train: int, test: int) -> bool:
    """Check explicit counts after the manifest has been verified."""
    if type(train) is not int or type(test) is not int or train < 0 or test < 0:
        raise ValueError("expected counts must be nonnegative")
    records = manifest.get("instances")
    if not isinstance(records, list) or any(
        not isinstance(record, dict) or not isinstance(record.get("split"), str)
        for record in records
    ):
        return False
    return bool(
        sum(record["split"] == "train" for record in records) == train
        and sum(record["split"] == "test" for record in records) == test
    )
