"""Canonical hashing for initial population plans and cohorts."""

import hashlib
import json
from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray


def cohort_hash(
    instance_id: str, instance_sha256: str, decisions: NDArray[np.generic]
) -> str:
    """Hash a cohort's identity metadata and raw decision bytes."""
    digest = hashlib.sha256()
    digest.update(
        canonical_json(
            {
                "instance_id": instance_id,
                "instance_sha256": instance_sha256,
                "dtype": decisions.dtype.str,
                "shape": list(decisions.shape),
            }
        )
    )
    digest.update(decisions.tobytes(order="C"))
    return digest.hexdigest()


def plan_hash(payload: Mapping[str, object]) -> str:
    """Hash the canonical JSON representation of a plan payload."""
    return hashlib.sha256(canonical_json(payload)).hexdigest()


def canonical_json(payload: Mapping[str, object]) -> bytes:
    """Serialize a payload deterministically as UTF-8 JSON."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
