"""Local persistence behavior, independent of scientific protocols."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from mohh.core.storage import replace_bytes, write_new_text


def test_publication_never_replaces_existing_file(tmp_path):
    path = tmp_path / "result.json"
    write_new_text(path, "first")
    with pytest.raises(FileExistsError):
        write_new_text(path, "second")
    assert path.read_text(encoding="utf-8") == "first"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["result.json"]


def test_concurrent_writers_publish_only_one_complete_value(tmp_path):
    path = tmp_path / "result.json"

    def attempt(content):
        try:
            write_new_text(path, content)
            return True
        except FileExistsError:
            return False

    with ThreadPoolExecutor(max_workers=2) as executor:
        successes = list(executor.map(attempt, ["a" * 1000, "b" * 1000]))
    assert sum(successes) == 1
    assert path.read_text(encoding="utf-8") in {"a" * 1000, "b" * 1000}


def test_replacement_overwrites_content_and_cleans_up_on_failure(
    monkeypatch, tmp_path
):
    path = tmp_path / "value.bin"
    replace_bytes(path, b"first")
    replace_bytes(path, b"second")
    assert path.read_bytes() == b"second"

    def fail(*args):
        raise OSError("simulated filesystem failure")

    monkeypatch.setattr("mohh.core.storage.os.replace", fail)
    with pytest.raises(OSError, match="simulated"):
        replace_bytes(path, b"third")
    assert path.read_bytes() == b"second"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["value.bin"]


def test_failed_publication_removes_temporary_file(monkeypatch, tmp_path):
    def fail(*args):
        raise OSError("simulated filesystem failure")

    monkeypatch.setattr("mohh.core.storage.os.link", fail)
    with pytest.raises(OSError, match="simulated"):
        write_new_text(tmp_path / "result.json", "content")
    assert list(tmp_path.iterdir()) == []
