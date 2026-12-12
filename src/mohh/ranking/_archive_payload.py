"""Payload validation for archive snapshots."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


def validate_payload(payload: Mapping[str, Any]) -> None:
    """Require the exact archive payload structure and its identity fields."""
    if not isinstance(payload, Mapping):
        raise ValueError("archive payload must be a mapping")
    if set(payload) != {"context_id", "fronts", "consolidated", "nadir"}:
        raise ValueError("archive payload has an invalid structure")
    context_id = payload["context_id"]
    fronts = payload["fronts"]
    if not isinstance(context_id, str) or not isinstance(fronts, Mapping):
        raise ValueError("archive payload values are invalid")
    for candidate_id in fronts:
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise ValueError("archive candidate identity is invalid")


def validate_empty_payload(payload: Mapping[str, Any]) -> None:
    """Require an empty payload to declare empty derived values."""
    if list(payload["consolidated"]) != [] or list(payload["nadir"]) != []:
        raise ValueError("empty archive derived values are inconsistent")


def validate_restored(restored: Any, payload: Mapping[str, Any]) -> None:
    """Require the rebuilt derived values to equal the payload's."""
    if not np.array_equal(restored.consolidated, np.asarray(payload["consolidated"])):
        raise ValueError("archive consolidated front is inconsistent")
    if not np.array_equal(restored.nadir, np.asarray(payload["nadir"])):
        raise ValueError("archive nadir is inconsistent")


__all__ = ["validate_empty_payload", "validate_payload", "validate_restored"]
