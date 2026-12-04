"""Tests for the provider-independent LLaMEA search core."""

import pytest

from mohh.search.llamea import LLaMEAConfig, run_llamea


def test_llamea_accepts_only_improvements_by_default():
    proposals = iter((3, 1, 2))
    result = run_llamea(
        4,
        LLaMEAConfig(iterations=3),
        generate=lambda _candidate, _iteration: next(proposals),
        evaluate=float,
    )
    assert result.incumbent == 1
    assert result.scores == (4.0, 3.0, 1.0, 1.0)
    assert result.accepted == (True, True, False)


def test_llamea_rejects_invalid_budget():
    with pytest.raises(ValueError, match="positive"):
        LLaMEAConfig(iterations=0)
