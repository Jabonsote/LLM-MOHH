"""Tests for identity-based dataset resolution."""

import pytest

from mohh.datasets import build_manifest
from mohh.datasets_registry import resolve_instance


def test_resolve_instance_uses_manifest_identity_and_hash(tmp_path):
    (tmp_path / "one.dat").write_text("data", encoding="utf-8")
    manifest = build_manifest(
        tmp_path, [{"id": "train-1", "path": "one.dat", "split": "train"}]
    )
    assert resolve_instance(tmp_path, manifest, "train-1") == tmp_path / "one.dat"
    (tmp_path / "one.dat").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        resolve_instance(tmp_path, manifest, "train-1")


def test_resolve_instance_rejects_malformed_manifest(tmp_path):
    with pytest.raises(ValueError, match="instances must be a list"):
        resolve_instance(tmp_path, {"instances": {}}, "missing")
    with pytest.raises(ValueError, match="path and sha256"):
        resolve_instance(
            tmp_path,
            {"instances": [{"id": "x", "path": "x.dat"}]},
            "x",
        )
