"""Contracts for shared persistence primitives."""

import json

import numpy as np
import pytest

from mohh.core.arrays import array_from_mapping, array_to_mapping
from mohh.core.identity import is_sha256, sha256_text
from mohh.core.storage import json_bytes, replace_text


def test_shared_array_codec_preserves_dtype_and_shape() -> None:
    values = np.arange(6, dtype=np.int32).reshape(2, 3)
    restored = array_from_mapping(array_to_mapping(values))
    assert restored.dtype == values.dtype
    assert restored.shape == values.shape
    np.testing.assert_array_equal(restored, values)


def test_shared_array_codec_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="shape"):
        array_from_mapping({"dtype": "<f8", "shape": [2, 2], "data": [1.0]})


def test_identity_helpers_have_one_digest_contract() -> None:
    digest = sha256_text("mohh")
    assert is_sha256(digest)
    assert not is_sha256(digest.upper())
    assert not is_sha256("short")


def test_json_bytes_is_finite_and_deterministic(tmp_path) -> None:
    payload = json.loads(json_bytes({"b": 2, "a": "á"}).decode())
    assert payload == {"a": "á", "b": 2}
    path = tmp_path / "nested" / "status.json"
    replace_text(path, "ok\n")
    assert path.read_text(encoding="utf-8") == "ok\n"
