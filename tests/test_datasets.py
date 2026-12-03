"""Synthetic split tests; no historical dataset is accessed."""

import pytest

from mohh.datasets import build_manifest


def test_distinct_files_with_same_historical_name_are_distinct(tmp_path):
    train, test = tmp_path / "train", tmp_path / "test"
    train.mkdir()
    test.mkdir()
    (train / "same.txt").write_text("first", encoding="utf-8")
    (test / "same.txt").write_text("second", encoding="utf-8")
    entries = [
        {"id": "train-1", "path": "train/same.txt", "split": "train"},
        {"id": "test-1", "path": "test/same.txt", "split": "test"},
    ]
    first = build_manifest(tmp_path, entries)
    assert first == build_manifest(tmp_path, entries)
    (test / "same.txt").write_text("changed", encoding="utf-8")
    assert (
        first["dataset_sha256"] != build_manifest(tmp_path, entries)["dataset_sha256"]
    )


def test_identical_content_across_splits_is_rejected(tmp_path):
    (tmp_path / "a").write_text("same", encoding="utf-8")
    (tmp_path / "b").write_text("same", encoding="utf-8")
    entries = [
        {"id": "a", "path": "a", "split": "train"},
        {"id": "b", "path": "b", "split": "test"},
    ]
    with pytest.raises(ValueError, match="different splits"):
        build_manifest(tmp_path, entries)


def test_paths_cannot_escape_dataset_root(tmp_path):
    root = tmp_path / "dataset"
    root.mkdir()
    (tmp_path / "outside").write_text("data", encoding="utf-8")
    with pytest.raises(ValueError, match="inside"):
        build_manifest(root, [{"id": "a", "path": "../outside", "split": "train"}])


def test_duplicate_instance_ids_are_rejected(tmp_path):
    (tmp_path / "a").write_text("data", encoding="utf-8")
    entries = [
        {"id": "same", "path": "a", "split": "train"},
        {"id": "same", "path": "a", "split": "train"},
    ]
    with pytest.raises(ValueError, match="unique"):
        build_manifest(tmp_path, entries)
