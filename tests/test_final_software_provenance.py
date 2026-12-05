"""Software-provenance capture tests for final-evaluation artifacts."""

import subprocess
from pathlib import Path

from mohh.experiments.final_software_provenance import (
    capture_final_software_provenance,
)


def test_capture_records_commit_runtime_dependencies_and_clean_state(tmp_path: Path):
    repository = _git_repository(tmp_path)

    provenance = capture_final_software_provenance(repository / "src" / "mohh")

    assert provenance["schema"] == "final-software-provenance-1"
    assert provenance["source_commit"] == _git(repository, "rev-parse", "HEAD")
    assert provenance["dirty_tree"] is False
    assert provenance["working_tree_status"] == []
    assert len(provenance["tracked_diff_sha256"]) == 64
    assert provenance["python_version"]
    assert provenance["python_implementation"]
    assert set(provenance["dependencies"]) == {"numpy", "pymoo", "rfc8785"}
    assert provenance["dependencies"]["pymoo"]


def test_capture_detects_dirty_tree_and_hashes_tracked_changes(tmp_path: Path):
    repository = _git_repository(tmp_path)
    first = capture_final_software_provenance(repository)
    (repository / "src" / "mohh" / "module.py").write_text(
        "VALUE = 2\n", encoding="utf-8"
    )
    (repository / "untracked.txt").write_text("pending\n", encoding="utf-8")

    changed = capture_final_software_provenance(repository)

    assert changed["source_commit"] == first["source_commit"]
    assert changed["dirty_tree"] is True
    assert any("untracked.txt" in row for row in changed["working_tree_status"])
    assert changed["tracked_diff_sha256"] != first["tracked_diff_sha256"]
    assert changed["code_sha256"] != first["code_sha256"]


def test_capture_rejects_paths_outside_a_git_repository(tmp_path: Path):
    import pytest

    with pytest.raises(ValueError, match="git provenance"):
        capture_final_software_provenance(tmp_path)


def _git_repository(path: Path) -> Path:
    repository = path / "repository"
    package = repository / "src" / "mohh"
    package.mkdir(parents=True)
    (repository / "pyproject.toml").write_text(
        '[project]\nname="llm-mohh"\n'
        'dependencies=["numpy>=2", "pymoo>=0.6", "rfc8785>=0.1"]\n',
        encoding="utf-8",
    )
    (repository / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    (package / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
    _git(repository, "init", "-q")
    _git(repository, "config", "user.email", "tests@example.invalid")
    _git(repository, "config", "user.name", "Provenance tests")
    _git(repository, "add", ".")
    _git(repository, "commit", "-qm", "baseline")
    return repository


def _git(repository: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repository), *arguments],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()
