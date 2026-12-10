"""Capture software provenance for final-evaluation experiment manifests."""

from __future__ import annotations

import hashlib
import importlib.metadata
import platform
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

from mohh.core.provenance import package_provenance


def capture_final_software_provenance(repository: Path) -> dict[str, Any]:
    """Return code, checkout, interpreter and direct dependency evidence."""
    root = _repository_root(repository)
    package_dir = root / "src" / "mohh"
    package = package_provenance(package_dir)
    status = _git(root, "status", "--porcelain=v1", "--untracked-files=all")
    tracked_diff = _git(root, "diff", "HEAD", "--binary")
    return {
        "schema": "final-software-provenance-1",
        "source_commit": _git(root, "rev-parse", "HEAD").decode().strip(),
        "dirty_tree": bool(status.strip()),
        "working_tree_status": status.decode("utf-8", errors="replace").splitlines(),
        "tracked_diff_sha256": hashlib.sha256(tracked_diff).hexdigest(),
        "code_sha256": package["code_sha256"],
        "lock_sha256": package["lock_sha256"],
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "python_executable": sys.executable,
        "dependencies": _runtime_dependencies(root),
    }


def _repository_root(path: Path) -> Path:
    result = _git(path, "rev-parse", "--show-toplevel")
    return Path(result.decode().strip()).resolve()


def _git(repository: Path, *arguments: str) -> bytes:
    try:
        result = subprocess.run(
            ["git", "-C", str(repository), *arguments],
            check=True,
            capture_output=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError(
            f"could not capture git provenance for {repository}"
        ) from error
    return result.stdout


def _runtime_dependencies(repository: Path) -> dict[str, str | None]:
    document = tomllib.loads(
        (repository / "pyproject.toml").read_text(encoding="utf-8")
    )
    requirements = document.get("project", {}).get("dependencies", [])
    names = set()
    for requirement in requirements:
        match = re.match(r"\s*([A-Za-z0-9_.-]+)", requirement)
        if match:
            names.add(match.group(1).lower())
    return {name: _installed_version(name) for name in sorted(names)}


def _installed_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None
