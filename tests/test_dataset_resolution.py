"""Tests for identity-based dataset resolution."""

import pytest

from mohh.data.datasets import build_manifest
from mohh.data.datasets_registry import load_verified_instance, resolve_instance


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


def test_load_verified_instance_injects_format_loader(tmp_path):
    path = tmp_path / "one.dat"
    path.write_text("payload", encoding="utf-8")
    manifest = build_manifest(
        tmp_path, [{"id": "one", "path": path.name, "split": "train"}]
    )
    assert (
        load_verified_instance(
            tmp_path, manifest, "one", lambda resolved: resolved.read_text()
        )
        == "payload"
    )
    with pytest.raises(TypeError, match="loader"):
        load_verified_instance(tmp_path, manifest, "one", object())


@pytest.mark.parametrize("instance_id", ["", " ", None, 1])
def test_resolve_instance_requires_nonempty_identity(tmp_path, instance_id):
    with pytest.raises(ValueError, match="identity"):
        resolve_instance(tmp_path, {}, instance_id)


def test_resolve_instance_rejects_non_mapping_manifest(tmp_path):
    with pytest.raises(ValueError, match="manifest"):
        resolve_instance(tmp_path, [], "one")


def test_resolve_instance_rejects_malformed_hash(tmp_path):
    (tmp_path / "one.dat").write_text("data", encoding="utf-8")
    with pytest.raises(ValueError, match="path and sha256"):
        resolve_instance(
            tmp_path,
            {"instances": [{"id": "one", "path": "one.dat", "sha256": "A" * 64}]},
            "one",
        )
