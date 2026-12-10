"""Code diversity statistics (CrystalBLEU approximation) for saved operators."""

from mohh.analysis.code_diversity import (
    code_tokens,
    diversification_points,
    diversity,
    diversity_report,
    metric_mode,
)

IDENTICAL = "def crossover(a, b, s):\n    return a, b\n"
OTHER = "def crossover(x, y, seed):\n    n = len(x)\n    return y[::-1], x[::-1]\n"


def test_tokens_extract_names_and_operators() -> None:
    tokens = code_tokens(IDENTICAL)
    assert "crossover" in tokens
    assert "def" in tokens
    assert "return" in tokens


def test_identical_codes_have_zero_diversity() -> None:
    assert diversity([IDENTICAL, IDENTICAL]) == 0.0


def test_different_codes_have_positive_diversity() -> None:
    assert diversity([IDENTICAL, OTHER]) > 0.0


def test_fewer_than_two_codes_give_zero() -> None:
    assert diversity([IDENTICAL]) == 0.0


def test_points_are_emitted_every_n_codes() -> None:
    codes = [IDENTICAL, OTHER] * 6
    points = diversification_points(codes, every=4)
    assert [point["codes"] for point in points] == [4, 8, 12]


def test_report_is_serializable_and_labelled() -> None:
    report = diversity_report([IDENTICAL, OTHER])
    assert report["schema"] == "code-diversity-1"
    assert report["mode"] == metric_mode()
    assert report["codes"] == 2
    assert "CrystalBLEU" in report["metric"]
