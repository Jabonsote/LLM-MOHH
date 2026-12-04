"""Independent tests for modulo-selection probability metrics."""

import pytest

from mohh.characterization.probabilities import modulo_probabilities


def test_modulo_probabilities_match_known_256_codon_counts():
    result = modulo_probabilities(3)
    assert result.counts == (86, 85, 85)
    assert sum(result.probabilities) == pytest.approx(1.0)
    assert result.normalized_entropy is not None


def test_single_alternative_has_zero_entropy_and_no_normalization():
    result = modulo_probabilities(1)
    assert result.counts == (256,)
    assert result.entropy_bits == 0
    assert result.normalized_entropy is None
