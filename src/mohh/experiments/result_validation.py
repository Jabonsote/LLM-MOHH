"""Schema and integrity validation for persisted MOEA result artifacts."""

import hashlib
import json
from pathlib import Path
from typing import Any

from mohh.experiments._result_array_validation import (
    valid_arrays,
    valid_initial_cohort,
)
from mohh.experiments._result_field_validation import (
    has_supported_schema,
    reject_duplicate_keys,
    valid_bounds,
    valid_header,
    valid_timings,
)
from mohh.experiments.checkpoint_validation import valid_checkpoints

__all__ = ["verify_result_payload", "read_result_payload", "artifact_hash"]


def verify_result_payload(payload: object) -> bool:
    """Validate supported schema, content hash, arrays, and budget fields."""
    try:
        return bool(
            isinstance(payload, dict)
            and has_supported_schema(payload)
            and valid_header(payload)
            and payload["content_sha256"] == artifact_hash(payload)
            and valid_bounds(payload)
            and valid_arrays(payload)
            and valid_timings(payload)
            and valid_initial_cohort(payload)
            and valid_checkpoints(payload)
        )
    except (ValueError, TypeError, KeyError):
        return False


def read_result_payload(path: Path) -> dict[str, Any]:
    """Read a result JSON object while rejecting duplicate keys."""
    payload = json.loads(
        path.read_text(encoding="utf-8"), object_pairs_hook=reject_duplicate_keys
    )
    if not isinstance(payload, dict):
        raise ValueError("result artifact must contain a JSON object")
    return payload


def artifact_hash(payload: dict[str, Any]) -> str:
    """Hash an artifact without including its own checksum."""
    unsigned = {key: value for key, value in payload.items() if key != "content_sha256"}
    encoded = json.dumps(
        unsigned,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
