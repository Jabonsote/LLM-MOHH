"""Offline verification tests for final-frame-result artifacts."""

from __future__ import annotations

import copy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mohh.evaluation.final import FinalObservation, evaluate_final_frame
from mohh.experiments import verify_final_frame_artifact
from mohh.experiments.final_artifact_payloads import (
    final_frame_payload,
    json_bytes,
    raw_observations_payload,
)


def _observations() -> tuple[FinalObservation, ...]:
    methods = ("ge", "llamea", "cx", "pmx")
    rows = []
    for method_index, method in enumerate(methods):
        for repetition in range(3):
            offset = float(method_index + repetition / 10)
            rows.append(
                FinalObservation(
                    candidate_id=f"candidate-{method}",
                    method=method,
                    instance_id="instance-1",
                    instance_sha256=sha256(b"instance-1").hexdigest(),
                    dataset_split="synthetic",
                    repetition=repetition,
                    run_id=f"{method}-{repetition}",
                    seed=100 + repetition,
                    evaluator_moea_id="moead",
                    budget_id="budget-1",
                    requested_generations=3,
                    objective_evaluations=12,
                    completed_generations=2,
                    population_size=4,
                    front=np.asarray(
                        [[offset, 8.0 - offset], [offset + 0.2, 7.0 - offset]]
                    ),
                )
            )
    return tuple(rows)


def _artifacts() -> tuple[bytes, bytes, dict[str, Any]]:
    raw_bytes = json_bytes(raw_observations_payload(_observations()))
    observations = _observations()
    frame = evaluate_final_frame(observations, "all")
    frame_payload = final_frame_payload(frame, sha256(raw_bytes).hexdigest())
    return raw_bytes, json_bytes(frame_payload), frame_payload


def test_verifies_frame_artifact_from_paths_and_returns_recomputed_result(
    tmp_path: Path,
) -> None:
    raw_bytes, frame_bytes, _ = _artifacts()
    raw_path = tmp_path / "final-observations.json"
    frame_path = tmp_path / "final-frame-all.json"
    raw_path.write_bytes(raw_bytes)
    frame_path.write_bytes(frame_bytes)

    verified = verify_final_frame_artifact(frame_path, raw_path)

    assert verified.frame_id == "all"
    assert (
        verified.snapshot_id == evaluate_final_frame(_observations(), "all").snapshot_id
    )


def test_accepts_exact_artifact_bytes_as_inputs() -> None:
    raw_bytes, frame_bytes, _ = _artifacts()

    result = verify_final_frame_artifact(frame_bytes, raw_bytes)

    assert result.budget_id == "budget-1"


@pytest.mark.parametrize(
    ("field", "replacement", "message"),
    [
        ("schema", "final-frame-result-2", "schema"),
        ("protocol_version", "final-hv-v2", "protocol"),
        ("snapshot_id", "final-frame-v5:wrong", "snapshot_id"),
        ("instance_bounds", {}, "instance_bounds"),
        ("consolidated_fronts", {}, "consolidated_fronts"),
        ("scores", [], "scores"),
        ("median_fronts", [], "median_fronts"),
        ("instance_diagnostics", {"instance-1": "bad"}, "instance_diagnostics"),
    ],
)
def test_rejects_frame_payload_discrepancies(
    field: str, replacement: Any, message: str
) -> None:
    raw_bytes, _, payload = _artifacts()
    changed = copy.deepcopy(payload)
    changed[field] = replacement

    with pytest.raises(ValueError, match=message):
        verify_final_frame_artifact(json_bytes(changed), raw_bytes)


def test_raw_digest_is_calculated_from_exact_supplied_bytes() -> None:
    raw_bytes, frame_bytes, _ = _artifacts()

    with pytest.raises(ValueError, match="raw observations SHA-256"):
        verify_final_frame_artifact(frame_bytes, raw_bytes + b"\n")


def test_frame_budget_selects_only_matching_raw_observations() -> None:
    rows = _observations()
    other_budget = tuple(
        replace(
            item,
            budget_id="budget-2",
            run_id=f"{item.run_id}-budget-2",
        )
        for item in rows
    )
    all_rows = rows + other_budget
    raw_bytes = json_bytes(raw_observations_payload(all_rows))
    expected = evaluate_final_frame(rows, "all")
    frame_bytes = json_bytes(
        final_frame_payload(expected, sha256(raw_bytes).hexdigest())
    )

    verified = verify_final_frame_artifact(frame_bytes, raw_bytes)

    assert verified.budget_id == "budget-1"
    assert len(verified.observations) == len(rows)
