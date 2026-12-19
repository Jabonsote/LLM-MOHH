"""Periodic prior refinement and combine selection in the LLaMEA strategy."""

from collections import Counter

from mohh.search.llamea.strategy import build_proposal_context

PRIORS = (
    ("llamea:prior:0001", "a" * 64),
    ("llamea:prior:0002", "b" * 64),
    ("llamea:prior:0003", "c" * 64),
)


def _context(iteration: int, **overrides):
    values = {
        "seed": 7,
        "iteration": iteration,
        "incumbent_id": "llamea:incumbent",
        "incumbent": "source",
        "fingerprint": lambda candidate: "f" * 64,
        "prior_every": 0,
        "prior_candidates": (),
        "operator_policy": None,
    }
    values.update(overrides)
    return build_proposal_context(**values)


def test_no_prior_refinement_without_prior_every() -> None:
    assert _context(10, prior_candidates=PRIORS).prior_source is None


def test_prior_every_refines_a_prior_at_each_multiple_without_replacement() -> None:
    refined = [
        _context(iteration, prior_every=2, prior_candidates=PRIORS).prior_source
        for iteration in range(1, 7)
    ]
    assert refined == [None, 0, None, 1, None, 2]


def test_prior_every_wraps_around_and_forces_refine() -> None:
    context = _context(8, prior_every=2, prior_candidates=PRIORS)
    assert context.prior_source == 0
    assert context.strategy == "refine_prior"
    assert context.prompt_source_candidate_id == PRIORS[0][0]


def test_combine_policy_only_applies_with_two_priors() -> None:
    assert (
        _context(3, operator_policy="cluster", prior_candidates=PRIORS[:1]).prior_source
        is None
    )


def test_combine_policy_selects_a_prior_when_two_exist() -> None:
    contexts = [
        _context(iteration, operator_policy="cluster", prior_candidates=PRIORS)
        for iteration in range(40)
    ]
    assert any(context.prior_source is not None for context in contexts)


def test_combine_balances_actual_prior_uses_and_excludes_incumbent():
    used = []
    for iteration in range(1550):
        context = _context(
            iteration, operator_policy="cluster", prior_candidates=PRIORS,
            prior_usage=Counter(used), fingerprint=lambda _: PRIORS[0][1],
        )
        if context.strategy == "combine":
            used.append(context.prior_source)
    assert used and 0 not in used
    assert abs(used.count(1) - used.count(2)) <= 1


def test_minimal_policy_never_combines() -> None:
    contexts = [
        _context(iteration, operator_policy="minimal", prior_candidates=PRIORS)
        for iteration in range(40)
    ]
    assert all(context.prior_source is None for context in contexts)
