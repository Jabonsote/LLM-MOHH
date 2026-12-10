"""Tests for reproducible dataset subset selection."""

import pytest

from mohh.data.dataset_sampling import (
    DatasetSelection,
    available_selections,
    decremental_schedule,
    generation_batch,
    incremental_schedule,
    register_selection,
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


def test_decremental_mode_keeps_a_shrinking_prefix():
    schedule = decremental_schedule(INSTANCES, (1.0, 0.5, 0.1))

    assert [len(subset) for _, subset in schedule] == [10, 5, 1]
    assert all(
        set(current) <= set(previous)
        for (_, previous), (_, current) in zip(schedule, schedule[1:])
    )


def test_custom_strategy_is_registered_and_selectable():
    register_selection("every-other", lambda values, fraction, seed: tuple(values[::2]))

    assert "every-other" in available_selections()
    assert (
        select_instances(INSTANCES, DatasetSelection("every-other")) == INSTANCES[::2]
    )


def test_generation_batch_is_fixed_without_rotation():
    selection = DatasetSelection("random", 0.3, seed=7)

    assert generation_batch(INSTANCES, selection, 0) == generation_batch(
        INSTANCES, selection, 5
    )


def test_generation_batch_rotates_and_stays_reproducible():
    selection = DatasetSelection("random", 0.3, seed=7)
    batches = [generation_batch(INSTANCES, selection, g, rotate=True) for g in range(4)]

    assert len({batch for batch in batches}) > 1
    assert batches[2] == generation_batch(INSTANCES, selection, 2, rotate=True)
    assert all(len(batch) == 3 for batch in batches)
