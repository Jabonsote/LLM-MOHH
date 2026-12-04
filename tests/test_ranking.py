"""Independent mathematical tests for the ranking protocol primitives."""

import pytest

from mohh.ranking import (
    average_fitness,
    descending_positions,
    fitness_from_indicator_rows,
)


def test_equal_indicator_values_receive_average_positions():
    assert descending_positions([8, 8, 3]) == (1.5, 1.5, 3.0)


def test_fitness_averages_ranks_across_instances():
    indicators = [
        [850, 720, 910, 650],
        [12, 18, 10, 15],
        [4500, 5100, 3900, 4200],
    ]
    assert average_fitness(
        [descending_positions(row) for row in indicators]
    ) == pytest.approx((7 / 3, 5 / 3, 3.0, 3.0))


def test_empty_or_incompatible_cohorts_are_rejected():
    with pytest.raises(ValueError):
        descending_positions([])
    with pytest.raises(ValueError):
        average_fitness([[1.0], [1.0, 2.0]])


def test_indicator_rows_are_ranked_and_averaged_by_the_shared_primitive():
    rows = ((850, 720, 910, 650), (12, 18, 10, 15))
    assert fitness_from_indicator_rows(rows) == pytest.approx((2.5, 2.0, 2.5, 3.0))


def test_indicator_rows_require_at_least_one_row():
    with pytest.raises(ValueError, match="instance"):
        fitness_from_indicator_rows(())


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), True])
def test_non_finite_or_boolean_indicators_are_rejected(value):
    with pytest.raises(TypeError):
        descending_positions([value])
