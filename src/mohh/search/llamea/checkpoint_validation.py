"""Cross-component checks for resumable LLaMEA evaluator state."""

from typing import TypeVar

from mohh.search.llamea.contracts import CandidateFingerprint, candidate_fingerprint
from mohh.search.llamea.models import LLaMEAConfig
from mohh.search.llamea.state import LLaMEASearchState

Candidate = TypeVar("Candidate")


def expected_evaluator_state(
    state: LLaMEASearchState[Candidate],
    fingerprint: CandidateFingerprint[Candidate],
) -> tuple[dict[str, str], tuple[str, ...]]:
    """Derive candidate identities and active comparison cohort from search state."""
    fingerprints = {"llamea:initial": state.initial_fingerprint}
    fingerprints.update(
        {
            f"llamea:proposal:{index}": candidate_fingerprint(fingerprint, item)
            for index, item in enumerate(state.proposals, start=1)
        }
    )
    if not state.completed_iterations:
        return fingerprints, ("llamea:initial",)
    accepted = [index + 1 for index, value in enumerate(state.accepted[:-1]) if value]
    incumbent = f"llamea:proposal:{accepted[-1]}" if accepted else "llamea:initial"
    proposal = f"llamea:proposal:{state.completed_iterations}"
    return fingerprints, (incumbent, proposal)


def validate_resume_identity(
    initial: Candidate,
    config: LLaMEAConfig,
    fingerprint: CandidateFingerprint[Candidate],
    state: LLaMEASearchState[Candidate],
) -> None:
    """Reject checkpoints whose search configuration or candidates differ."""
    if (
        state.target_iterations != config.iterations
        or state.accept_equal != config.accept_equal
        or state.generation_retries != config.generation_retries
    ):
        raise ValueError("LLaMEA checkpoint configuration does not match")
    candidates = (initial, *state.proposals)
    if any(
        candidate_fingerprint(fingerprint, candidate) != expected
        for candidate, expected in zip(
            candidates, state.candidate_fingerprints, strict=True
        )
    ):
        raise ValueError("LLaMEA checkpoint candidate fingerprints do not match")
    accepted = [index + 1 for index, value in enumerate(state.accepted) if value]
    incumbent_index = accepted[-1] if accepted else 0
    if (
        candidate_fingerprint(fingerprint, state.incumbent)
        != state.candidate_fingerprints[incumbent_index]
    ):
        raise ValueError("LLaMEA checkpoint incumbent content does not match")
