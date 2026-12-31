"""Append-only experiment artifact writes and integrity verification."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mohh.core.storage import json_bytes, replace_bytes, write_new_bytes

ARTIFACT_CATEGORIES = frozenset(
    {
        "checkpoints",
        "events",
        "raw",
        "results",
        "operators",
        "prompts",
        "llm",
        "analysis",
        "benchmark",
        "reports",
        "resources",
    }
)


@dataclass(frozen=True)
class ArtifactStore:
    """Artifact access scoped to one experiment run."""

    directory: Path
    experiment_id: str
    run_id: str

    def write(self, category: str, name: str, content: bytes) -> dict[str, Any]:
        """Atomically write one artifact and an immutable hash-index record."""
        _validate_artifact_name(category, name, content)
        path = self.directory / category / name
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            write_new_bytes(path, content)
        except FileExistsError:
            if path.read_bytes() != content:
                raise
        record = self._record(category, path, content)
        record_id = hashlib.sha256(_canonical_json(record)).hexdigest()
        index = self.directory / "artifact-index" / f"{record_id}.json"
        index.parent.mkdir(parents=True, exist_ok=True)
        _write_index_once(index, record)
        return record

    def replace(self, category: str, name: str, content: bytes) -> dict[str, Any]:
        """Replace a mutable artifact and its previous integrity record.

        This is reserved for paths explicitly documented as mutable, such as
        ``operators/best.py``. Ordinary experiment artifacts remain append-only
        through :meth:`write`.
        """
        _validate_artifact_name(category, name, content)
        path = self.directory / category / name
        relative = path.relative_to(self.directory).as_posix()
        record = self._record(category, path, content)
        record_id = hashlib.sha256(_canonical_json(record)).hexdigest()
        index = self.directory / "artifact-index" / f"{record_id}.json"
        if path.exists() and path.read_bytes() == content and index.exists():
            return record
        path.parent.mkdir(parents=True, exist_ok=True)
        for candidate in (self.directory / "artifact-index").glob("*.json"):
            if candidate == index:
                continue
            try:
                previous = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(previous, dict) and previous.get("path") == relative:
                candidate.unlink()
        replace_bytes(path, content)
        index.parent.mkdir(parents=True, exist_ok=True)
        _write_index_once(index, record)
        return record

    def verify(self) -> tuple[dict[str, Any], ...]:
        """Check index identities, files, sizes, hashes, and unindexed files."""
        records = []
        indexed_paths = set()
        for index in sorted((self.directory / "artifact-index").glob("*.json")):
            record = json.loads(index.read_text(encoding="utf-8"))
            relative = Path(record.get("path", ""))
            if not _valid_index(record, relative, self.experiment_id, self.run_id) or (
                index.stem != hashlib.sha256(_canonical_json(record)).hexdigest()
            ):
                raise ValueError(f"invalid artifact index: {index.name}")
            content = (self.directory / relative).read_bytes()
            if len(content) != record.get("size_bytes") or hashlib.sha256(
                content
            ).hexdigest() != record.get("sha256"):
                raise ValueError(f"artifact integrity check failed: {relative}")
            records.append(record)
            indexed_paths.add(relative.as_posix())
        actual_paths = _artifact_paths(self.directory)
        if actual_paths != indexed_paths:
            raise ValueError("experiment contains missing or unindexed artifacts")
        return tuple(records)

    def _record(self, category: str, path: Path, content: bytes) -> dict[str, Any]:
        return {
            "schema": "experiment-artifact-1",
            "experiment_id": self.experiment_id,
            "run_id": self.run_id,
            "category": category,
            "path": path.relative_to(self.directory).as_posix(),
            "size_bytes": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
        }


def _validate_artifact_name(category: str, name: str, content: bytes) -> None:
    if category not in ARTIFACT_CATEGORIES:
        raise ValueError("unsupported experiment artifact category")
    relative = Path(name)
    if (
        not name
        or relative.is_absolute()
        or not relative.parts
        or any(part in {"", ".", ".."} for part in relative.parts)
    ):
        raise ValueError("artifact name must be a safe relative path")
    if not isinstance(content, bytes):
        raise TypeError("artifact content must be bytes")


def _valid_index(
    record: dict[str, Any], relative: Path, experiment_id: str, run_id: str
) -> bool:
    return (
        record.get("schema") == "experiment-artifact-1"
        and record.get("experiment_id") == experiment_id
        and record.get("run_id") == run_id
        and not relative.is_absolute()
        and len(relative.parts) >= 2
        and relative.parts[0] in ARTIFACT_CATEGORIES
        and all(part not in {"", ".", ".."} for part in relative.parts)
    )


def _artifact_paths(directory: Path) -> set[str]:
    return {
        path.relative_to(directory).as_posix()
        for category in ARTIFACT_CATEGORIES
        for path in (directory / category).rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    }


def _canonical_json(record: dict[str, Any]) -> bytes:
    return json_bytes(record, ensure_ascii=True).removesuffix(b"\n")


def _write_index_once(index: Path, record: dict[str, Any]) -> None:
    encoded = json_bytes(record, indent=2, ensure_ascii=True)
    try:
        write_new_bytes(index, encoded)
    except FileExistsError:
        if index.read_bytes() != encoded:
            raise ValueError(f"artifact index collision: {index.name}")
