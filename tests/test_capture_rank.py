"""Tests for the harness, not scientific regression against a reference."""

import subprocess
import sys
from pathlib import Path

import pytest

from scripts.characterization import capture_rank


def test_permission_is_required_before_reference_access(monkeypatch, tmp_path):
    def forbidden(_):
        pytest.fail("reference must not be inspected without permission")

    monkeypatch.setattr(capture_rank, "reference_commit", forbidden)
    with pytest.raises(SystemExit) as error:
        capture_rank.main(["--reference", str(tmp_path), "--output", "unused.json"])
    assert error.value.code == 2


def test_reference_outside_plan_is_rejected_before_capture(monkeypatch, tmp_path):
    reference = tmp_path / "reference"
    reference.mkdir()
    monkeypatch.setattr(
        capture_rank, "capture", lambda *args: pytest.fail("capture must not run")
    )
    with pytest.raises(SystemExit) as error:
        capture_rank.main(
            [
                "--reference",
                str(reference),
                "--output",
                str(tmp_path / "fixture.json"),
                "--permission-confirmed",
            ]
        )
    assert error.value.code == 2


def test_fixture_outside_authorized_directory_is_rejected(monkeypatch, tmp_path):
    reference = tmp_path / "plan" / "reference"
    reference.mkdir(parents=True)
    monkeypatch.setattr(
        capture_rank, "reference_commit", lambda _: capture_rank.REFERENCE_COMMIT
    )
    monkeypatch.setattr(
        capture_rank, "capture", lambda *args: pytest.fail("capture must not run")
    )
    with pytest.raises(SystemExit) as error:
        capture_rank.main(
            [
                "--reference",
                str(reference),
                "--output",
                str(tmp_path / "fixture.json"),
                "--permission-confirmed",
            ]
        )
    assert error.value.code == 2


def test_reference_must_match_frozen_commit(monkeypatch, tmp_path):
    responses = iter([str(tmp_path), "wrong\n"])
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: next(responses))
    with pytest.raises(ValueError, match="reference commit mismatch"):
        capture_rank.reference_commit(tmp_path)


def test_modified_reference_is_rejected(monkeypatch, tmp_path):
    responses = iter([str(tmp_path), capture_rank.REFERENCE_COMMIT, " M source.py\n"])
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: next(responses))
    with pytest.raises(ValueError, match="modified or untracked files"):
        capture_rank.reference_commit(tmp_path)


def test_ignored_reference_source_files_are_rejected(monkeypatch, tmp_path):
    responses = iter(
        [str(tmp_path), capture_rank.REFERENCE_COMMIT, "", "src/mohh/x.py\n"]
    )
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: next(responses))
    with pytest.raises(ValueError, match="contains ignored files"):
        capture_rank.reference_commit(tmp_path)


def test_repeated_observations_must_agree(monkeypatch, tmp_path):
    plan = tmp_path / "plan"
    reference = plan / "reference"
    reference.mkdir(parents=True)
    fixtures = tmp_path / "tests" / "fixtures"
    fixtures.mkdir(parents=True)
    monkeypatch.setattr(capture_rank, "WORKSPACE", tmp_path)
    monkeypatch.setattr(
        capture_rank, "reference_commit", lambda _: capture_rank.REFERENCE_COMMIT
    )
    observations = iter([{"outputs": [1]}, {"outputs": [2]}])
    monkeypatch.setattr(capture_rank, "capture", lambda *args: next(observations))
    output = fixtures / "rank.json"
    with pytest.raises(RuntimeError, match="differ"):
        capture_rank.main(
            [
                "--reference",
                str(reference),
                "--output",
                str(output),
                "--permission-confirmed",
            ]
        )
    assert not output.exists()


def test_cli_refuses_execution_without_permission(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            str(Path(capture_rank.__file__)),
            "--reference",
            str(tmp_path),
            "--output",
            str(tmp_path / "capture.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "confirmed permission" in result.stderr
    assert not (tmp_path / "capture.json").exists()


def test_existing_fixture_is_not_overwritten(monkeypatch, tmp_path):
    reference = tmp_path / "plan" / "reference"
    reference.mkdir(parents=True)
    fixtures = tmp_path / "tests" / "fixtures"
    fixtures.mkdir(parents=True)
    output = fixtures / "rank.json"
    output.write_text("existing", encoding="utf-8")
    monkeypatch.setattr(capture_rank, "WORKSPACE", tmp_path)
    monkeypatch.setattr(
        capture_rank, "capture", lambda *args: pytest.fail("must not execute")
    )
    with pytest.raises(SystemExit) as error:
        capture_rank.main(
            [
                "--reference",
                str(reference),
                "--output",
                str(output),
                "--permission-confirmed",
            ]
        )
    assert error.value.code == 2
    assert output.read_text(encoding="utf-8") == "existing"


def test_two_processes_capture_synthetic_oracle(tmp_path):
    pytest.importorskip("numpy")
    package = tmp_path / "src" / "mohh" / "generation" / "utilities" / "algorithm"
    package.mkdir(parents=True)
    (tmp_path / "src" / "mohh" / "__init__.py").write_text("", encoding="utf-8")
    (package / "HH_auxiliars.py").write_text(
        "def compute_rank(values):\n    return [len(values)] * len(values)\n",
        encoding="utf-8",
    )
    first = capture_rank.capture(tmp_path, sys.executable)
    second = capture_rank.capture(tmp_path, sys.executable)
    assert first == second
    assert first["outputs"] == [[3, 3, 3], [4, 4, 4, 4], [4, 4, 4, 4]]
    assert first["rng_before"] == first["rng_after"]
    assert not (package / "__pycache__").exists()


def test_external_homonym_is_never_imported(tmp_path):
    pytest.importorskip("numpy")
    (tmp_path / "src" / "mohh").mkdir(parents=True)
    with pytest.raises(subprocess.CalledProcessError) as error:
        capture_rank.capture(tmp_path, sys.executable)
    assert "reference root must be a regular package" in error.value.stderr


def test_reference_must_be_checkout_root(monkeypatch, tmp_path):
    monkeypatch.setattr(
        subprocess, "check_output", lambda *a, **k: str(tmp_path.parent)
    )
    with pytest.raises(ValueError, match="checkout root"):
        capture_rank.reference_commit(tmp_path)


def test_symlinked_module_outside_reference_is_not_executed(tmp_path):
    pytest.importorskip("numpy")
    source = tmp_path / "reference" / "src"
    package = source / "mohh" / "generation" / "utilities" / "algorithm"
    package.mkdir(parents=True)
    (source / "mohh" / "__init__.py").write_text("", encoding="utf-8")
    marker = tmp_path / "executed"
    external = tmp_path / "external.py"
    external.write_text(f"open({str(marker)!r}, 'w').write('bad')\n", encoding="utf-8")
    (package / "HH_auxiliars.py").symlink_to(external)
    with pytest.raises(subprocess.CalledProcessError) as error:
        capture_rank.capture(tmp_path / "reference", sys.executable)
    assert "resolves outside source" in error.value.stderr
    assert not marker.exists()


def test_pythonpath_contamination_is_ignored(monkeypatch, tmp_path):
    pytest.importorskip("numpy")
    bad = tmp_path / "bad" / "mohh"
    bad.mkdir(parents=True)
    marker = tmp_path / "executed"
    (bad / "__init__.py").write_text(
        f"open({str(marker)!r}, 'w').write('bad')\n", encoding="utf-8"
    )
    monkeypatch.setenv("PYTHONPATH", str(bad.parent))
    reference = tmp_path / "empty-reference"
    (reference / "src").mkdir(parents=True)
    with pytest.raises(subprocess.CalledProcessError):
        capture_rank.capture(reference, sys.executable)
    assert not marker.exists()
