"""Provenance lockfile ownership tests."""

from pathlib import Path

from mohh.provenance import _nearest_lockfile


def test_provenance_uses_lockfile_only_from_matching_project_root(tmp_path: Path):
    project = tmp_path / "project"
    package = project / "src" / "mohh"
    package.mkdir(parents=True)
    (project / "uv.lock").write_text("project-lock", encoding="utf-8")
    (project / "pyproject.toml").write_text(
        '[project]\nname = "llm-mohh"\n', encoding="utf-8"
    )
    assert _nearest_lockfile(package) == project / "uv.lock"


def test_provenance_ignores_unrelated_lockfile(tmp_path: Path):
    package = tmp_path / "src" / "mohh"
    package.mkdir(parents=True)
    (tmp_path / "uv.lock").write_text("other-project", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "other-project"\n', encoding="utf-8"
    )
    assert _nearest_lockfile(package) is None
