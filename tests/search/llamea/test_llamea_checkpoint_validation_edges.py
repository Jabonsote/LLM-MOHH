"""Edge contracts for LLaMEA checkpoint identity validation."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from mohh.infrastructure.checkpoints.llamea_codec import (
    decode_state_payload,
    encode_state_payload,
)
from mohh.search.llamea import run_llamea
from mohh.search.llamea.checkpoint_validation import (
    expected_evaluator_state,
    validate_resume_identity,
)
from mohh.search.llamea.evaluation_state import validate_search_checkpoint
from mohh.search.llamea.models import LLaMEAConfig
from mohh.search.llamea.state import ProposalGenerationFailure
from mohh.search.llamea.transitions import initial_state


def _evaluate(cohort):
    scores = {"root": 5.0, "accepted": 1.0, "rejected": 8.0, "latest": 0.5}
    return tuple(scores[item.candidate] for item in cohort)


def _initial_checkpoint():
    return initial_state(
        "root", LLaMEAConfig(iterations=3), repr, _evaluate, lambda *_: "unused"
    )


def _accepted_checkpoint():
    proposals = iter(("accepted", "rejected", "latest"))
    return run_llamea(
        "root",
        LLaMEAConfig(iterations=3),
        generate=lambda *_: next(proposals),
        evaluate_cohort=_evaluate,
        candidate_fingerprint=repr,
    ).checkpoint_state


def _identity_snapshot(state):
    return (
        state.initial_candidate,
        state.incumbent,
        state.proposals,
        state.candidate_fingerprints,
        state.accepted,
        state.scores,
        state.evaluator_state,
        state.generation_state,
    )


def _assert_unchanged(state, before):
    after = _identity_snapshot(state)
    assert after == before
    assert after[0] is before[0]
    assert after[1] is before[1]
    assert after[2] is before[2]
    assert after[6] is before[6]
    assert after[7] is before[7]


@pytest.mark.parametrize(
    ("config", "message"),
    [
        (LLaMEAConfig(iterations=2), "configuration"),
        (LLaMEAConfig(iterations=3, accept_equal=True), "configuration"),
    ],
)
def test_rejects_checkpoint_from_different_search_configuration(config, message):
    state = _initial_checkpoint()
    before = _identity_snapshot(state)

    with pytest.raises(ValueError, match=message):
        validate_resume_identity("root", config, repr, state)

    _assert_unchanged(state, before)


@pytest.mark.parametrize("candidate_change", ["initial", "proposal"])
def test_rejects_changed_candidate_fingerprint_without_mutation(candidate_change):
    state = _accepted_checkpoint()
    assert state is not None
    fingerprints = list(state.candidate_fingerprints)
    index = 0 if candidate_change == "initial" else 2
    fingerprints[index] = "forged-fingerprint"
    changes = {"candidate_fingerprints": tuple(fingerprints)}
    if candidate_change == "initial":
        changes["initial_fingerprint"] = "forged-fingerprint"
    changed = replace(state, **changes)
    before = _identity_snapshot(changed)

    with pytest.raises(ValueError, match="candidate fingerprints"):
        validate_resume_identity("root", LLaMEAConfig(iterations=3), repr, changed)

    _assert_unchanged(changed, before)


def test_rejects_divergent_incumbent_even_when_its_id_is_valid():
    state = _accepted_checkpoint()
    assert state is not None and state.incumbent_id == "llamea:proposal:3"
    changed = replace(state, incumbent="different-candidate")
    before = _identity_snapshot(changed)

    with pytest.raises(ValueError, match="incumbent content"):
        validate_resume_identity("root", LLaMEAConfig(iterations=3), repr, changed)

    _assert_unchanged(changed, before)


def test_initial_checkpoint_without_completed_iterations_has_initial_cohort():
    state = _initial_checkpoint()
    before = _identity_snapshot(state)

    validate_resume_identity("root", LLaMEAConfig(iterations=3), repr, state)

    assert state.completed_iterations == 0
    assert state.proposals == ()
    assert expected_evaluator_state(state, repr) == (
        {"llamea:initial": repr("root")},
        ("llamea:initial",),
    )
    _assert_unchanged(state, before)


def test_prior_acceptances_select_latest_incumbent_and_current_proposal():
    state = _accepted_checkpoint()
    assert state is not None
    assert state.accepted == (True, False, True)
    before = _identity_snapshot(state)

    validate_resume_identity("root", LLaMEAConfig(iterations=3), repr, state)

    fingerprints, cohort = expected_evaluator_state(state, repr)
    assert fingerprints == {
        "llamea:initial": repr("root"),
        "llamea:proposal:1": repr("accepted"),
        "llamea:proposal:2": repr("rejected"),
        "llamea:proposal:3": repr("latest"),
    }
    assert cohort == ("llamea:proposal:1", "llamea:proposal:3")
    _assert_unchanged(state, before)


def test_evaluator_checkpoint_keeps_strong_prior_fingerprints_on_resume():
    state = _initial_checkpoint()
    expected, cohort = expected_evaluator_state(state, repr)
    fingerprints = {
        **expected,
        "llamea:prior:initial": expected["llamea:initial"],
        "llamea:prior:0001": "prior-cx",
        "llamea:prior:0002": "prior-pmx",
    }
    restored = SimpleNamespace(
        fingerprints=fingerprints,
        active_cohort=cohort,
        ranking_snapshot=SimpleNamespace(
            candidate_ids=set(fingerprints),
            fitness={state.incumbent_id: state.incumbent_score},
        ),
    )

    validate_search_checkpoint(
        restored,
        expected,
        cohort,
        state.incumbent_id,
        state.incumbent_score,
    )


def test_evaluator_checkpoint_rejects_incomplete_prior_identity_sequence():
    state = _initial_checkpoint()
    expected, cohort = expected_evaluator_state(state, repr)
    fingerprints = {
        **expected,
        "llamea:prior:initial": expected["llamea:initial"],
        "llamea:prior:0002": "prior-pmx",
    }
    restored = SimpleNamespace(
        fingerprints=fingerprints,
        active_cohort=cohort,
        ranking_snapshot=SimpleNamespace(
            candidate_ids=set(fingerprints),
            fitness={state.incumbent_id: state.incumbent_score},
        ),
    )

    with pytest.raises(ValueError, match="prior fingerprints"):
        validate_search_checkpoint(
            restored,
            expected,
            cohort,
            state.incumbent_id,
            state.incumbent_score,
        )


@pytest.mark.parametrize(
    (
        "schema",
        "keep_retries",
        "keep_failures",
        "expected_retries",
        "expected_failures",
    ),
    (
        ("llamea-search-state-3", False, False, 0, False),
        ("llamea-search-state-4", True, True, 0, True),
        ("llamea-search-state-5", True, True, 2, True),
    ),
)
def test_repair_schema_reads_previous_checkpoint_versions(
    schema, keep_retries, keep_failures, expected_retries, expected_failures
):
    failure = ProposalGenerationFailure(
        0, 0, "parsing", "ValueError", "request-0", True, True
    )
    state = replace(
        _accepted_checkpoint(),
        generation_retries=2,
        generation_failures=(failure,),
    )
    payload = encode_state_payload(state, lambda candidate: candidate)
    payload["schema"] = schema
    payload.pop("proposal_strategy_seed")
    payload.pop("operator_families")
    payload.pop("best_score")
    payload.pop("best_iteration")
    for item in payload["feedback"]:
        item.pop("repair_stage")
        item.pop("repair_cause_type")
    if not keep_retries:
        payload.pop("generation_retries")
    if not keep_failures:
        payload.pop("generation_failures")

    restored = decode_state_payload(payload, lambda candidate: str(candidate))

    assert restored.generation_retries == expected_retries
    assert restored.generation_failures == (
        state.generation_failures if expected_failures else ()
    )
    assert restored.feedback == state.feedback
