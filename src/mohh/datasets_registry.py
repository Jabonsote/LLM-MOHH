"""Identity-based dataset instance resolution."""

import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")


def resolve_instance(root: Path, manifest: dict[str, Any], instance_id: str) -> Path:
    """Resolve and verify one manifest entry by identity, not filename."""
    raw_records = manifest.get("instances", [])
    if not isinstance(raw_records, list):
        raise ValueError("manifest instances must be a list")
    records = [
        record
        for record in raw_records
        if isinstance(record, dict) and record.get("id") == instance_id
    ]
    if len(records) != 1:
        raise ValueError(f"instance identity is not unique: {instance_id}")
    record = records[0]
    relative_path = record.get("path")
    expected_hash = record.get("sha256")
    if not isinstance(relative_path, str) or not isinstance(expected_hash, str):
        raise ValueError("manifest instance requires path and sha256")
    path = (root / relative_path).resolve(strict=True)
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError("manifest instance is outside dataset root")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected_hash:
        raise ValueError("instance content hash does not match manifest")
    return path


def load_verified_instance(
    root: Path,
    manifest: dict[str, Any],
    instance_id: str,
    loader: Callable[[Path], T],
) -> T:
    """Resolve an identity-checked path and delegate parsing to an injected loader."""
    if not callable(loader):
        raise TypeError("instance loader must be callable")
    return loader(resolve_instance(root, manifest, instance_id))
