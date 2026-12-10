"""Tests for reproducible dataset subset selection."""

import pytest

from mohh.data.dataset_sampling import (
    DatasetSelection,
    incremental_schedule,
    select_instances,
)

INSTANCES = tuple(f"i{index}" for index in range(10))


def test_all_mode_returns_every_instance_by_default():
    assert select_instances(INSTANCES, DatasetSelection()) == INSTANCES


def test_random_mode_is_a_deterministic_fraction():
    selection = DatasetSelection("random", 0.3, seed=7)
    first = select_instances(INSTANCES, selection)
    second = select_instances(INSTANCES, DatasetSelection("random", 0.3, seed=7))

    assert len(first) == 3
    assert first == second
    assert first == tuple(sorted(first, key=INSTANCES.index))


def test_random_mode_changes_with_the_seed():
    sizes = {
        select_instances(INSTANCES, DatasetSelection("random", 0.5, seed))
        for seed in (1, 2, 3)
    }
    assert len(sizes) > 1


def test_incremental_mode_returns_nested_prefixes():
    schedule = incremental_schedule(INSTANCES, (0.1, 0.5, 1.0))

    assert [len(subset) for _, subset in schedule] == [1, 5, 10]
    assert all(
        set(previous) <= set(current)
        for (_, previous), (_, current) in zip(schedule, schedule[1:])
    )


def test_selection_rejects_invalid_parameters():
    with pytest.raises(ValueError, match="mode"):
        DatasetSelection("unknown")
    with pytest.raises(ValueError, match="fraction"):
        DatasetSelection("random", 0.0)
    with pytest.raises(ValueError, match="fraction"):
        DatasetSelection("random", 1.5)
    with pytest.raises(ValueError, match="seed"):
        DatasetSelection("random", 0.5, seed=-1)
    with pytest.raises(ValueError, match="empty"):
        select_instances((), DatasetSelection())


def test_selection_payload_is_recorded():
    assert DatasetSelection("incremental", 0.25, 3).to_mapping() == {
        "mode": "incremental",
        "fraction": 0.25,
        "seed": 3,
    }
