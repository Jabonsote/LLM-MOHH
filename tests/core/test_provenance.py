"""Provenance lockfile ownership tests."""

from pathlib import Path

import pytest

from mohh.core.provenance import (
    _nearest_lockfile,
    experiment_provenance,
    package_provenance,
)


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


def test_wheel_package_does_not_inherit_checkout_lockfile(tmp_path: Path):
    project = tmp_path / "checkout"
    package = project / ".venv" / "lib" / "python3.12" / "site-packages" / "mohh"
    package.mkdir(parents=True)
    (project / "uv.lock").write_text("another revision", encoding="utf-8")
    (project / "pyproject.toml").write_text(
        '[project]\nname = "llm-mohh"\n', encoding="utf-8"
    )

    assert _nearest_lockfile(package) is None


def test_provenance_hashes_explicit_scientific_resources(tmp_path: Path):
    package = tmp_path / "package"
    package.mkdir()
    resource = tmp_path / "grammar.bnf"
    resource.write_text("<start> ::= cx", encoding="utf-8")
    first = package_provenance(package, resources={"grammar.bnf": resource})
    resource.write_text("<start> ::= pmx", encoding="utf-8")
    second = package_provenance(package, resources={"grammar.bnf": resource})
    assert first["code_sha256"] != second["code_sha256"]


def test_package_provenance_hashes_all_package_python_files(tmp_path: Path):
    package = tmp_path / "src" / "mohh"
    module = package / "subpkg" / "new_feature.py"
    module.parent.mkdir(parents=True)
    module.write_text("VALUE = 1\n", encoding="utf-8")
    first = package_provenance(package)
    module.write_text("VALUE = 2\n", encoding="utf-8")
    second = package_provenance(package)
    assert first["code_sha256"] != second["code_sha256"]


def test_package_provenance_reports_unavailable_lockfile_as_none(tmp_path: Path):
    package = tmp_path / "src" / "mohh"
    package.mkdir(parents=True)
    assert package_provenance(package)["lock_sha256"] is None


def test_package_provenance_uses_lockfile_of_identified_project(tmp_path: Path):
    project = tmp_path / "project"
    package = project / "src" / "mohh"
    package.mkdir(parents=True)
    lockfile = project / "uv.lock"
    lockfile.write_text("project lock", encoding="utf-8")
    (project / "pyproject.toml").write_text(
        '[project]\nname = "llm-mohh"\n', encoding="utf-8"
    )
    assert package_provenance(package)["lock_sha256"] is not None


def test_package_provenance_ignores_lockfile_of_unidentified_project(
    tmp_path: Path,
):
    project = tmp_path / "project"
    package = project / "src" / "mohh"
    package.mkdir(parents=True)
    (project / "uv.lock").write_text("unrelated lock", encoding="utf-8")
    (project / "pyproject.toml").write_text(
        '[project]\nname = "different-project"\n', encoding="utf-8"
    )
    assert package_provenance(package)["lock_sha256"] is None


@pytest.mark.parametrize(
    "label", ["../secret", "/absolute/path", "C:\\secret", "nested\\file"]
)
def test_provenance_rejects_unsafe_resource_labels(tmp_path: Path, label: str):
    resource = tmp_path / "resource.bnf"
    resource.write_text("<start> ::= cx", encoding="utf-8")
    with pytest.raises(ValueError, match="safe relative"):
        package_provenance(tmp_path, resources={label: resource})


def test_provenance_rejects_resource_paths_that_are_not_files(tmp_path: Path):
    with pytest.raises(ValueError, match="safe relative"):
        package_provenance(tmp_path, resources={"grammar.bnf": tmp_path})


def test_experiment_provenance_preserves_existing_fields_and_resource_hashing(
    tmp_path: Path,
):
    package = tmp_path / "package"
    package.mkdir()
    resource = tmp_path / "grammar.bnf"
    resource.write_text("<start> ::= cx", encoding="utf-8")
    result = experiment_provenance(package, [], [], resources={"grammar.bnf": resource})
    assert set(result) == {
        "dataset_sha256",
        "code_sha256",
        "lock_sha256",
        "python",
        "platform",
        "machine",
    }
    assert result["lock_sha256"] is None
