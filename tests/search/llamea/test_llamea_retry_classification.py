from types import SimpleNamespace

from mohh.search.llamea._proposal_attempts import _proposal_generation_failures
from mohh.search.llamea.state import ProposalGenerationFailure


def test_evaluation_transport_failures_consume_generation_budget():
    state = SimpleNamespace(
        current_failures=lambda _iteration: (
            ProposalGenerationFailure(0, 0, "evaluation", "OSError", None, False, True),
            ProposalGenerationFailure(
                0, 1, "evaluation", "TimeoutError", None, False, True
            ),
            ProposalGenerationFailure(
                0, 2, "validation", "CircuitBreaker", None, False, True
            ),
            ProposalGenerationFailure(
                0, 3, "provider", "ValueError", "request-0", True, True
            ),
            ProposalGenerationFailure(
                0, 4, "evaluation", "ValueError", None, False, True
            ),
        )
    )

    failures = _proposal_generation_failures(state, 0)

    assert [failure.cause_type for failure in failures] == [
        "OSError",
        "TimeoutError",
        "ValueError",
    ]
    assert [failure.stage for failure in failures] == [
        "evaluation",
        "evaluation",
        "provider",
    ]
