"""Content-addressed provenance for local scientific experiments."""

import hashlib
import platform
import sys
import tomllib
from collections.abc import Mapping
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import rfc8785


def experiment_provenance(
    package_dir: Path,
    distance: list[Any],
    flows: list[Any],
    *,
    resources: Mapping[str, Path] | None = None,
) -> dict[str, Any]:
    """Hash effective code, resources, data, and the nearest lockfile."""
    dataset = hashlib.sha256(rfc8785.dumps({"distance": distance, "flows": flows}))
    package = package_provenance(package_dir, resources=resources)
    return {
        "dataset_sha256": dataset.hexdigest(),
        **package,
        "python": sys.version,
        "platform": sys.platform,
        "machine": platform.machine(),
    }


def package_provenance(
    package_dir: Path,
    *,
    resources: Mapping[str, Path] | None = None,
) -> dict[str, str | None]:
    """Hash package Python files and named resources with project lock evidence."""
    files = {
        path.relative_to(package_dir).as_posix(): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in sorted(package_dir.rglob("*.py"))
    }
    files.update(_resource_hashes(resources or {}))
    lock = _nearest_lockfile(package_dir)
    return {
        "code_sha256": hashlib.sha256(rfc8785.dumps(files)).hexdigest(),
        "lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest() if lock else None,
    }


def _resource_hashes(resources: Mapping[str, Path]) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for label, path in resources.items():
        if not isinstance(path, Path) or not path.is_file():
            raise ValueError(
                "scientific resources must use safe relative labels and files"
            )
        key = f"resource/{_resource_label(label)}"
        if key in hashes:
            raise ValueError("scientific resource labels must be unique")
        hashes[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def _resource_label(label: str) -> str:
    if not isinstance(label, str) or not label.strip():
        raise ValueError("scientific resources must use safe relative labels and files")
    posix_label = PurePosixPath(label)
    windows_label = PureWindowsPath(label)
    if (
        posix_label == PurePosixPath(".")
        or posix_label.is_absolute()
        or ".." in posix_label.parts
        or "\\" in label
        or windows_label.is_absolute()
        or windows_label.drive
    ):
        raise ValueError("scientific resources must use safe relative labels and files")
    return posix_label.as_posix()


def _nearest_lockfile(package_dir: Path) -> Path | None:
    if {"site-packages", "dist-packages"} & set(package_dir.parts):
        return None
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
