from pathlib import Path

from mohh.cluster.experimental.distributed.pickle_queue import cleanup_completed


def test_cleanup_completed_removes_stopped_queue(tmp_path: Path) -> None:
    root = tmp_path / "llm-test"
    (root / "claims").mkdir(parents=True)
    (root / "STOPPED").touch()

    assert cleanup_completed(root)
    assert not root.exists()


def test_cleanup_completed_preserves_active_queue(tmp_path: Path) -> None:
    root = tmp_path / "llm-test"
    (root / "claims" / "active").mkdir(parents=True)
    (root / "STOPPED").touch()

    assert not cleanup_completed(root, timeout=0)
    assert root.exists()


def test_cleanup_completed_waits_for_all_consumers(tmp_path: Path) -> None:
    root = tmp_path / "llm-test"
    (root / "claims").mkdir(parents=True)
    (root / "stopped").mkdir()
    (root / "stopped/0").touch()
    (root / "STOPPED").touch()

    assert not cleanup_completed(root, timeout=0, expected_consumers=2)
    (root / "stopped/1").touch()
    assert cleanup_completed(root, expected_consumers=2)
