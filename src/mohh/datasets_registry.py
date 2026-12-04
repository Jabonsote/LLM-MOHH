"""Identity-based dataset instance resolution."""

import hashlib
from pathlib import Path
from typing import Any, cast


def resolve_instance(root: Path, manifest: dict[str, Any], instance_id: str) -> Path:
    """Resolve and verify one manifest entry by identity, not filename."""
    records = [
        record
        for record in manifest.get("instances", [])
        if record.get("id") == instance_id
    ]
    if len(records) != 1:
        raise ValueError(f"instance identity is not unique: {instance_id}")
    record = records[0]
    path = (root / cast(str, record["path"])).resolve(strict=True)
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError("manifest instance is outside dataset root")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != record.get("sha256"):
        raise ValueError("instance content hash does not match manifest")
    return path
