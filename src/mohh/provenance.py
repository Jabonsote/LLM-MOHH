"""Content-addressed provenance for local scientific experiments."""

import hashlib
import platform
import sys
import tomllib
from pathlib import Path
from typing import Any

import rfc8785


def experiment_provenance(
    package_dir: Path, distance: list[Any], flows: list[Any]
) -> dict[str, Any]:
    """Hash effective package code, data, and the nearest lockfile."""
    dataset = hashlib.sha256(rfc8785.dumps({"distance": distance, "flows": flows}))
    files = {
        path.relative_to(package_dir).as_posix(): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in sorted(package_dir.rglob("*.py"))
    }
    lock = _nearest_lockfile(package_dir)
    return {
        "dataset_sha256": dataset.hexdigest(),
        "code_sha256": hashlib.sha256(rfc8785.dumps(files)).hexdigest(),
        "lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest() if lock else None,
        "python": sys.version,
        "platform": sys.platform,
        "machine": platform.machine(),
    }


def _nearest_lockfile(package_dir: Path) -> Path | None:
    for parent in (package_dir, *package_dir.parents):
        candidate = parent / "uv.lock"
        if candidate.is_file() and _is_project_root(parent):
            return candidate
    return None


def _is_project_root(directory: Path) -> bool:
    project_file = directory / "pyproject.toml"
    try:
        document = tomllib.loads(project_file.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return False
    project = document.get("project")
    return isinstance(project, dict) and project.get("name") == "llm-mohh"
