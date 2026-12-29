from pathlib import Path

from mohh.cluster.experimental.distributed.pickle_queue import consume, create


def test_consume_processes_all_tasks_from_one_pending_snapshot(tmp_path: Path) -> None:
    root = tmp_path / "queue"
    create(root, range(20))

    assert consume(root, lambda value: value * 2) == 20
    assert len(list((root / "done").glob("*.pkl"))) == 20
