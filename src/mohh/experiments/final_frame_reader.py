"""Offline verification for persisted final-evaluation frame artifacts."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from typing import Any

from mohh.evaluation.final import (
    FRAME_METHODS,
    FinalFrameResult,
    evaluate_final_frame,
)
from mohh.evaluation.final_contracts import FINAL_PROTOCOL_VERSION
from mohh.evaluation.final_plan import FinalEvaluationPlan
from mohh.experiments.final_artifact_payloads import final_frame_payload, json_bytes
from mohh.experiments.final_observation_reader import observations_from_payload
from mohh.experiments.final_plan_reader import read_final_evaluation_plan

FRAME_SCHEMA = "final-frame-result-3"


def verify_final_frame_artifact(
    frame_artifact: str | Path | bytes,
    raw_observations: str | Path | bytes,
    *,
    plan: FinalEvaluationPlan | None = None,
    plan_artifact: str | Path | bytes | None = None,
) -> FinalFrameResult:
    """Verify a frame artifact against the exact bytes of its raw observations.

    Both paths and already-read bytes are accepted. Raw bytes are hashed before
    parsing so the digest check binds the result to the original artifact, not
    to a re-serialized version of its JSON.
    """
    frame_bytes = _read_artifact(frame_artifact, "final frame")
    raw_bytes = _read_artifact(raw_observations, "final observations")
    payload = _json_object(frame_bytes, "final frame")
    _validate_frame_header(payload)
    artifact_plan_id = payload.get("plan_id")
    if artifact_plan_id is not None and plan is None:
        source = plan_artifact
        if source is None and not isinstance(raw_observations, bytes):
            source = Path(raw_observations).with_name("final-evaluation-plan.json")
        if source is None:
            raise ValueError(
                "a plan artifact or plan object is required for this frame"
            )
        plan = read_final_evaluation_plan(source)
    if (plan.plan_id if plan is not None else None) != artifact_plan_id:
        raise ValueError("final evaluation plan identity does not match frame artifact")

    expected_raw_digest = sha256(raw_bytes).hexdigest()
    if payload.get("raw_observations_sha256") != expected_raw_digest:
        raise ValueError("raw observations SHA-256 does not match frame artifact")

    raw_payload = _json_object(raw_bytes, "final observations")
    observations = observations_from_payload(raw_payload)
    budget_id = payload["budget_id"]
    budget_observations = tuple(
        item for item in observations if item.budget_id == budget_id
    )
    if not budget_observations:
        raise ValueError(f"raw observations contain no rows for budget {budget_id!r}")

    frame_id = payload["frame_id"]
    if frame_id not in FRAME_METHODS:
        raise ValueError(f"unknown final comparison frame: {frame_id!r}")
    expected = evaluate_final_frame(budget_observations, frame_id, plan=plan)
    expected_payload = final_frame_payload(expected, expected_raw_digest)
    _compare_canonical_payloads(payload, expected_payload)
    return expected


def _read_artifact(source: str | Path | bytes, label: str) -> bytes:
    if isinstance(source, bytes):
        return source
    try:
        return Path(source).read_bytes()
    except OSError as error:
        raise ValueError(f"cannot read {label} artifact: {error}") from error


def _json_object(content: bytes, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(content)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} artifact is not valid JSON: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{label} artifact must be a JSON object")
    return payload


def _validate_frame_header(payload: dict[str, Any]) -> None:
    if payload.get("schema") != FRAME_SCHEMA:
        raise ValueError(f"unsupported final frame schema: {payload.get('schema')!r}")
    if payload.get("protocol_version") != FINAL_PROTOCOL_VERSION:
        raise ValueError(
            f"unsupported final frame protocol: {payload.get('protocol_version')!r}"
        )
    for field in ("frame_id", "budget_id", "raw_observations_sha256"):
        if not isinstance(payload.get(field), str):
            raise ValueError(f"final frame artifact requires string {field}")


def _compare_canonical_payloads(
    actual: dict[str, Any], expected: dict[str, Any]
) -> None:
    if actual.keys() != expected.keys():
        missing = sorted(expected.keys() - actual.keys())
        extra = sorted(actual.keys() - expected.keys())
        raise ValueError(
            "final frame artifact has unexpected or missing fields: "
            f"missing={missing}, extra={extra}"
        )
    for field in expected:
        actual_field = json_bytes({field: actual[field]})
        expected_field = json_bytes({field: expected[field]})
        if actual_field != expected_field:
            raise ValueError(f"final frame artifact differs at {field!r}")
