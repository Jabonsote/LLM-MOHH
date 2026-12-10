"""Synthetic split tests; no historical dataset is accessed."""

import json

import pytest

from mohh.cli.main import main
from mohh.data.datasets import build_manifest, matches_split_counts, verify_manifest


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
    assert verify_manifest(tmp_path, first)
    (test / "same.txt").write_text("changed", encoding="utf-8")
    assert not verify_manifest(tmp_path, first)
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


def test_instance_ids_cannot_be_whitespace(tmp_path):
    (tmp_path / "a").write_text("data", encoding="utf-8")
    with pytest.raises(ValueError, match="unique and nonempty"):
        build_manifest(tmp_path, [{"id": " ", "path": "a", "split": "train"}])


def test_missing_instance_is_detected(tmp_path):
    instance = tmp_path / "a"
    instance.write_text("data", encoding="utf-8")
    manifest = build_manifest(tmp_path, [{"id": "a", "path": "a", "split": "train"}])
    instance.unlink()
    assert not verify_manifest(tmp_path, manifest)


def test_split_counts_reject_malformed_manifests():
    assert not matches_split_counts({}, train=1, test=0)
    assert not matches_split_counts({"instances": {}}, train=1, test=0)
    assert not matches_split_counts({"instances": [{}]}, train=1, test=0)
    with pytest.raises(ValueError, match="nonnegative"):
        matches_split_counts({"instances": []}, train=True, test=0)


def test_symlink_outside_dataset_is_rejected(tmp_path):
    root = tmp_path / "dataset"
    root.mkdir()
    external = tmp_path / "outside"
    external.write_text("data", encoding="utf-8")
    (root / "link").symlink_to(external)
    with pytest.raises(ValueError, match="inside"):
        build_manifest(root, [{"id": "a", "path": "link", "split": "train"}])


def test_cli_builds_and_verifies_a_manifest(tmp_path, capsys):
    (tmp_path / "a").write_text("data", encoding="utf-8")
    entries = tmp_path / "entries.json"
    entries.write_text(
        json.dumps([{"id": "a", "path": "a", "split": "train"}]), encoding="utf-8"
    )
    assert main(["dataset-manifest", str(entries), "--root", str(tmp_path)]) == 0
    manifest = tmp_path / "manifest.json"
    manifest.write_text(capsys.readouterr().out, encoding="utf-8")
    assert main(["dataset-verify", str(manifest), "--root", str(tmp_path)]) == 0
    assert capsys.readouterr().out.strip() == "OK"
    assert (
        main(
            [
                "dataset-verify",
                str(manifest),
                "--root",
                str(tmp_path),
                "--train-count",
                "1",
                "--test-count",
                "0",
            ]
        )
        == 0
    )
    with pytest.raises(SystemExit):
        main(
            [
                "dataset-verify",
                str(manifest),
                "--root",
                str(tmp_path),
                "--train-count",
                "80",
                "--test-count",
                "20",
            ]
        )
