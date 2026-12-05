"""Contracts for immutable, content-addressed initial population plans."""

import copy
import hashlib
import json

import numpy as np
import pytest

from mohh.evaluation.initial_population_plan import (
    SCHEMA_VERSION,
    InitialPopulationCohort,
    InitialPopulationPlan,
)


def make_plan(decisions=None):
    matrix = np.asarray(
        decisions if decisions is not None else [[0, 1], [1, 0]], dtype=np.int64
    )
    cohort = InitialPopulationCohort(
        "instance-1", hashlib.sha256(b"instance").hexdigest(), matrix
    )
    return InitialPopulationPlan(
        "train",
        2,
        "design-v1",
        "random-v1",
        "sampling-config-v1",
        42,
        {cohort.instance_id: cohort},
    )


def test_plan_is_immutable_and_keeps_decisions_only():
    source = np.asarray([[0, 1], [1, 0]], dtype=np.int64)
    plan = make_plan(source)
    source[0, 0] = 9

    assert plan.cohorts["instance-1"].decisions.tolist() == [[0, 1], [1, 0]]
    assert not plan.cohorts["instance-1"].decisions.flags.writeable
    assert "objectives" not in json.dumps(plan.to_payload())
    with pytest.raises(TypeError):
        plan.cohorts["other"] = plan.cohorts["instance-1"]
    with pytest.raises(ValueError):
        plan.cohorts["instance-1"].decisions.setflags(write=True)


def test_payload_round_trip_preserves_content_identity_and_dtype():
    plan = make_plan()
    payload = plan.to_payload()
    restored = InitialPopulationPlan.from_payload(payload)

    assert restored == plan
    assert restored.plan_id == plan.plan_id
    assert restored.cohorts["instance-1"].decisions.dtype == np.dtype(np.int64)
    assert payload["schema_version"] == SCHEMA_VERSION


def test_plan_identity_changes_when_metadata_or_decisions_change():
    original = make_plan()
    changed_data = make_plan([[0, 1], [0, 1]])
    changed_metadata = InitialPopulationPlan(
        "train",
        2,
        "other-design",
        "random-v1",
        "sampling-config-v1",
        42,
        original.cohorts,
    )
    assert len({original.plan_id, changed_data.plan_id, changed_metadata.plan_id}) == 3


@pytest.mark.parametrize(
    "mutation",
    [
        lambda payload: payload.update(schema_version=99),
        lambda payload: payload.update(unrecognized=True),
        lambda payload: payload["cohorts"]["instance-1"].update(
            content_sha256="0" * 64
        ),
        lambda payload: payload["cohorts"]["instance-1"].update(shape=[3, 2]),
        lambda payload: payload["cohorts"]["instance-1"].update(
            instance_sha256="x" * 64
        ),
        lambda payload: payload.update(plan_id="0" * 64),
    ],
)
def test_payload_rejects_schema_or_content_changes(mutation):
    payload = copy.deepcopy(make_plan().to_payload())
    mutation(payload)
    with pytest.raises(ValueError):
        InitialPopulationPlan.from_payload(payload)


def test_payload_rejects_lossy_integer_decision_decoding():
    payload = copy.deepcopy(make_plan().to_payload())
    cohort = payload["cohorts"]["instance-1"]
    cohort["decisions"] = [[0.5, 1], [1, 0]]

    with pytest.raises(ValueError, match="lose information"):
        InitialPopulationPlan.from_payload(payload)


@pytest.mark.parametrize(
    "decisions",
    [
        np.empty((0, 2)),
        np.empty((2, 0)),
        np.asarray([1, 2]),
        np.asarray([[np.nan]]),
        np.asarray([[1]], dtype=object),
    ],
)
def test_cohort_rejects_invalid_decision_matrices(decisions):
    with pytest.raises(ValueError):
        InitialPopulationCohort(
            "instance-1", hashlib.sha256(b"instance").hexdigest(), decisions
        )


def test_plan_rejects_mismatched_cohort_key_and_invalid_repetition():
    cohort = make_plan().cohorts["instance-1"]
    with pytest.raises(ValueError, match="cohort keys"):
        InitialPopulationPlan("train", 1, "d", "s", "c", 1, {"wrong": cohort})
    with pytest.raises(ValueError, match="repetition"):
        InitialPopulationPlan(
            "train", True, "d", "s", "c", 1, {cohort.instance_id: cohort}
        )
