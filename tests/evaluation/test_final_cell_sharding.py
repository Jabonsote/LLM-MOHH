import pytest

from mohh.experiments.final_run_execution import _cell_shard_assignment, _claim_cell


def test_cell_shard_assignment_is_disabled_by_default(monkeypatch):
    monkeypatch.delenv("MOHH_FINAL_CELL_SHARD_INDEX", raising=False)
    monkeypatch.delenv("MOHH_FINAL_CELL_SHARD_COUNT", raising=False)

    assert _cell_shard_assignment() is None


def test_cell_shard_assignment_returns_partition(monkeypatch):
    monkeypatch.setenv("MOHH_FINAL_CELL_SHARD_INDEX", "1")
    monkeypatch.setenv("MOHH_FINAL_CELL_SHARD_COUNT", "4")

    assert _cell_shard_assignment() == (1, 4)


def test_cell_queue_claims_each_cell_once(monkeypatch, tmp_path):
    monkeypatch.setenv("MOHH_FINAL_CELL_QUEUE", str(tmp_path))

    assert _claim_cell(7)
    assert not _claim_cell(7)


@pytest.mark.parametrize(("index", "count"), (("x", "4"), ("4", "4"), ("0", "0")))
def test_cell_shard_assignment_rejects_invalid_partition(monkeypatch, index, count):
    monkeypatch.setenv("MOHH_FINAL_CELL_SHARD_INDEX", index)
    monkeypatch.setenv("MOHH_FINAL_CELL_SHARD_COUNT", count)

    with pytest.raises(ValueError):
        _cell_shard_assignment()
